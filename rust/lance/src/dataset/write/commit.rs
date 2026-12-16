// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_select::RowAddrTreeMap;
use lance_table::{
    format::{DataStorageFormat, Manifest, is_detached_version},
    io::commit::{CommitConfig, CommitHandler, ManifestNamingScheme},
};

use crate::{
    Dataset, Error, Result,
    dataset::{
        ManifestWriteConfig, ReadParams,
        builder::DatasetBuilder,
        commit_detached_transaction, commit_new_dataset, commit_transaction,
        refs::Refs,
        transaction::{Operation, TableMetadataUpdate, Transaction, UpdateMap},
    },
    session::Session,
};

use super::{WriteDestination, resolve_commit_handler};
use crate::dataset::branch_location::BranchLocation;
use crate::dataset::transaction::validate_operation;
use lance_core::utils::tracing::{DATASET_COMMITTED_EVENT, TRACE_DATASET_EVENTS};
use tracing::info;

/// Create a new commit from a [`Transaction`].
///
/// Transactions can be created using a write method like [`super::InsertBuilder::execute_uncommitted`].
#[derive(Debug, Clone)]
pub struct CommitBuilder<'a> {
    dest: WriteDestination<'a>,
    use_stable_row_ids: Option<bool>,
    enable_v2_manifest_paths: bool,
    storage_format: Option<LanceFileVersion>,
    commit_handler: Option<Arc<dyn CommitHandler>>,
    store_params: Option<ObjectStoreParams>,
    object_store: Option<Arc<ObjectStore>>,
    source_store: Option<Arc<ObjectStore>>,
    session: Option<Arc<Session>>,
    detached: bool,
    commit_config: CommitConfig,
    affected_rows: Option<RowAddrTreeMap>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
    timeout: Option<Duration>,
    table_metadata_update: Option<TableMetadataUpdate>,
}

/// Default timeout applied to [`CommitBuilder::execute`] when none is set.
pub const DEFAULT_COMMIT_TIMEOUT: Duration = Duration::from_secs(1800);

impl<'a> CommitBuilder<'a> {
    pub fn new(dest: impl Into<WriteDestination<'a>>) -> Self {
        Self {
            dest: dest.into(),
            use_stable_row_ids: None,
            enable_v2_manifest_paths: true,
            storage_format: None,
            commit_handler: None,
            store_params: None,
            object_store: None,
            source_store: None,
            session: None,
            detached: false,
            commit_config: Default::default(),
            affected_rows: None,
            transaction_properties: None,
            timeout: Some(DEFAULT_COMMIT_TIMEOUT),
            table_metadata_update: None,
        }
    }

    /// Whether to use stable row ids. This makes the `_rowid` column stable
    /// after compaction, but not updates.
    ///
    /// This is only used for new datasets. Existing datasets will use their
    /// existing setting.
    ///
    /// **Default is false.**
    pub fn use_stable_row_ids(mut self, use_stable_row_ids: bool) -> Self {
        self.use_stable_row_ids = Some(use_stable_row_ids);
        self
    }

    /// Pass the storage format to use for the dataset.
    ///
    /// This is only needed when creating a new empty table. If any data files are
    /// passed, the storage format will be inferred from the data files.
    ///
    /// All data files must use the same storage format as the existing dataset.
    /// If a different format is passed, an error will be returned.
    pub fn with_storage_format(mut self, storage_format: LanceFileVersion) -> Self {
        self.storage_format = Some(storage_format);
        self
    }

    /// Pass an object store to use.
    pub fn with_object_store(mut self, object_store: Arc<ObjectStore>) -> Self {
        self.object_store = Some(object_store);
        self
    }

    /// Pass the object store of the dataset being cloned from.
    ///
    /// Only used by `Operation::Clone`: the source manifest is read through this store
    /// while the new dataset is written through the destination store. This lets a clone
    /// cross object stores/accounts (e.g. between two Azure accounts), where the source
    /// is not reachable with the destination's credentials. Defaults to the destination
    /// store when not set, preserving same-store behavior.
    pub fn with_source_store(mut self, source_store: Arc<ObjectStore>) -> Self {
        self.source_store = Some(source_store);
        self
    }

    /// Pass a commit handler to use for the dataset.
    ///
    /// Takes precedence over the destination dataset's own handler. If not
    /// set, a `Dataset` destination commits through its own handler and a
    /// `Uri` destination resolves one from the uri.
    pub fn with_commit_handler(mut self, commit_handler: Arc<dyn CommitHandler>) -> Self {
        self.commit_handler = Some(commit_handler);
        self
    }

    /// Pass store parameters to use for the dataset.
    ///
    /// If an object store is passed, these parameters will be ignored.
    pub fn with_store_params(mut self, store_params: ObjectStoreParams) -> Self {
        self.store_params = Some(store_params);
        self
    }

    /// Pass a session to use for the dataset.
    ///
    /// If a session is not passed, but a dataset is used as the destination,
    /// then the dataset's session will be used.
    ///
    /// By passing a session or re-using a dataset, you can re-use the
    /// file metadata and index caches, which can significantly improve
    /// performance.
    pub fn with_session(mut self, session: Arc<Session>) -> Self {
        self.session = Some(session);
        self
    }

    ///  If set to true, and this is a new dataset, uses the new v2 manifest
    ///  paths. These allow constant-time lookups for the latest manifest on object storage.
    ///  This parameter has no effect on existing datasets. To migrate an existing
    ///  dataset, use the [`Dataset::migrate_manifest_paths_v2`] method. **Default is True.**
    ///
    /// <div class="warning">
    ///  WARNING: turning this on will make the dataset unreadable for older
    ///  versions of Lance (prior to 0.17.0).
    /// </div>
    pub fn enable_v2_manifest_paths(mut self, enable: bool) -> Self {
        self.enable_v2_manifest_paths = enable;
        self
    }

    /// Commit a version that is not part of the mainline history.
    ///
    /// This commit will never show up in the dataset's history.
    ///
    /// This can be used to stage changes or to handle "secondary" datasets
    /// whose lineage is tracked elsewhere.
    pub fn with_detached(mut self, detached: bool) -> Self {
        self.detached = detached;
        self
    }

    /// Set the maximum number of retries for commit operations.
    ///
    /// If a commit operation fails, it will be retried up to `max_retries` times.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.commit_config.num_retries = max_retries;
        self
    }

    pub fn with_skip_auto_cleanup(mut self, skip_auto_cleanup: bool) -> Self {
        self.commit_config.skip_auto_cleanup = skip_auto_cleanup;
        self
    }

    /// Provide the set of row addresses that were deleted or updated. This is
    /// used to perform fast conflict resolution.
    pub fn with_affected_rows(mut self, affected_rows: RowAddrTreeMap) -> Self {
        self.affected_rows = Some(affected_rows);
        self
    }

    /// Set a timeout for the commit operation.
    ///
    /// The timeout bounds the *entire* [`Self::execute`] / [`Self::execute_batch`]
    /// call, including all conflict retries — it is not applied per attempt.
    /// Pass `None` to disable the timeout entirely.
    ///
    /// The default is 30 minutes (see [`DEFAULT_COMMIT_TIMEOUT`]).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] if `timeout` is `Some(Duration::ZERO)` (raised
    ///   when [`Self::execute`] is called, not here).
    /// - [`Error::Timeout`] if the operation does not complete within the
    ///   timeout.
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// provide Configuration key-value pairs associated with this transaction.
    /// This is used to store metadata about the transaction, such as commit messages, engine information, etc.
    /// this properties map will be persisted as a part of the transaction object
    pub fn with_transaction_properties(
        mut self,
        transaction_properties: HashMap<String, String>,
    ) -> Self {
        self.transaction_properties = Some(Arc::new(transaction_properties));
        self
    }

    /// Change the table metadata in the same version as the transaction, with
    /// an update computed from the manifest the commit writes.
    ///
    /// Each commit attempt calls `update` with the manifest it is about to
    /// write: the transaction is applied, its new fragments have their ids, and
    /// the table metadata is that of the version the attempt builds on, with
    /// the transaction's own changes to it. This holds for an
    /// [`Operation::Overwrite`] too, which keeps the previous table metadata
    /// and numbers its fragments from 0. An [`Operation::Restore`] writes the
    /// restored version's fragments and table metadata, and the first commit
    /// of a new table has only the transaction's own table metadata, or for an
    /// [`Operation::Clone`] that of the source. The returned [`UpdateMap`] is applied
    /// to that manifest's table metadata. An attempt that loses the race to
    /// another writer is followed by one that calls `update` again, on the
    /// newer version.
    ///
    /// `update` runs inside the commit, so it should be quick and must not
    /// block. If it returns an error, the commit fails with that error and
    /// writes no version.
    ///
    /// The update is not recorded in the transaction, so a concurrent writer
    /// cannot tell that this commit changed an entry: an
    /// [`Operation::UpdateConfig`] that changes the same entry and lands
    /// afterwards overwrites it without a conflict. Change entries that are
    /// maintained this way only through `update`.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::CommitBuilder;
    /// # use lance::dataset::transaction::{Transaction, UpdateMap};
    /// # async fn commit(dataset: Arc<Dataset>, transaction: Transaction) -> Result<Dataset> {
    /// // Record the ids of the table's fragments in the version that has them.
    /// CommitBuilder::new(dataset)
    ///     .with_table_metadata_update(|manifest| {
    ///         let ids: Vec<String> = manifest.fragments.iter().map(|f| f.id.to_string()).collect();
    ///         Ok(UpdateMap {
    ///             update_entries: vec![("fragment_ids".to_string(), ids.join(",")).into()],
    ///             replace: false,
    ///         })
    ///     })
    ///     .execute(transaction)
    ///     .await
    /// # }
    /// ```
    pub fn with_table_metadata_update(
        mut self,
        update: impl Fn(&Manifest) -> Result<UpdateMap> + Send + Sync + 'static,
    ) -> Self {
        self.table_metadata_update = Some(TableMetadataUpdate::new(update));
        self
    }

    /// [`Self::with_table_metadata_update`] with an update that is already
    /// built, for a builder that commits on its caller's behalf.
    pub(crate) fn with_built_table_metadata_update(mut self, update: TableMetadataUpdate) -> Self {
        self.table_metadata_update = Some(update);
        self
    }

    pub async fn execute(self, transaction: Transaction) -> Result<Dataset> {
        let timeout = self.timeout;
        if let Some(t) = timeout
            && t.is_zero()
        {
            return Err(Error::invalid_input(
                "CommitBuilder timeout must be non-zero; pass `None` to disable",
            ));
        }
        // Box the inner future so wrapping it in `tokio::time::Timeout` does
        // not deepen the future type — downstream `async fn`s that await
        // `execute` otherwise hit the compiler's layout-query depth limit.
        let fut = Box::pin(self.execute_inner(transaction));
        match timeout {
            Some(t) => match tokio::time::timeout(t, fut).await {
                Ok(res) => res,
                Err(_) => Err(Error::timeout(format!(
                    "Commit timed out after {:?}. Increase the timeout via \
                     CommitBuilder::with_timeout or pass `None` to disable.",
                    t
                ))),
            },
            None => fut.await,
        }
    }

    async fn execute_inner(self, transaction: Transaction) -> Result<Dataset> {
        let session = self
            .session
            .or_else(|| self.dest.dataset().map(|ds| ds.session.clone()))
            .unwrap_or_default();

        // Store used to read the source manifest for a clone (see with_source_store).
        let source_store = self.source_store.clone();

        let (object_store, base_path, commit_handler) = match &self.dest {
            WriteDestination::Dataset(dataset) => (
                dataset.object_store.clone(),
                dataset.base.clone(),
                self.commit_handler
                    .clone()
                    .unwrap_or_else(|| dataset.commit_handler.clone()),
            ),
            WriteDestination::Uri(uri) => {
                let commit_handler = if let (Some(_), Some(commit_handler)) =
                    (&self.object_store, &self.commit_handler)
                {
                    commit_handler.clone()
                } else {
                    resolve_commit_handler(uri, self.commit_handler.clone(), &self.store_params)
                        .await?
                };
                let (object_store, base_path) = if let Some(passed_store) = self.object_store {
                    (
                        passed_store,
                        ObjectStore::extract_path_from_uri(session.store_registry(), uri)?,
                    )
                } else {
                    ObjectStore::from_uri_and_params(
                        session.store_registry(),
                        uri,
                        &self.store_params.clone().unwrap_or_default(),
                    )
                    .await?
                };
                (object_store, base_path, commit_handler)
            }
        };

        let dest = match &self.dest {
            WriteDestination::Dataset(dataset) => WriteDestination::Dataset(dataset.clone()),
            WriteDestination::Uri(uri) => {
                // Check if it already exists.
                let mut builder = DatasetBuilder::from_uri(uri)
                    .with_read_params(ReadParams {
                        store_options: self.store_params.clone(),
                        commit_handler: self.commit_handler.clone(),
                        ..Default::default()
                    })
                    .with_session(session.clone());

                // If we are using a detached version, we need to load the dataset.
                // Otherwise, we are writing to the main history, and need to check
                // out the latest version.
                if is_detached_version(transaction.read_version) {
                    builder = builder.with_version(transaction.read_version)
                }

                match builder.load().await {
                    Ok(dataset) => WriteDestination::Dataset(Arc::new(dataset)),
                    Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => {
                        WriteDestination::Uri(uri)
                    }
                    Err(e) => return Err(e),
                }
            }
        };

        if dest.dataset().is_none()
            && !matches!(
                transaction.operation,
                Operation::Overwrite { .. } | Operation::Clone { .. }
            )
        {
            return Err(Error::dataset_not_found(
                base_path.to_string(),
                "The dataset must already exist unless the operation is Overwrite".into(),
            ));
        }

        // Validate the operation before proceeding with the commit
        // This ensures that operations like Merge have proper validation for data integrity
        if let Some(dataset) = dest.dataset() {
            validate_operation(Some(&dataset.manifest), &transaction.operation)?;
        } else {
            validate_operation(None, &transaction.operation)?;
        }

        // A commit against a bare URI has no dataset to inherit the remap form from, so it
        // takes the process default; committing against an open dataset reuses that dataset's
        // caches, which are already partitioned by its form.
        let frag_reuse_remap_mode = match &dest {
            WriteDestination::Dataset(ds) => ds.frag_reuse_remap_mode,
            WriteDestination::Uri(_) => crate::dataset::default_frag_reuse_remap_mode(),
        };

        let (metadata_cache, index_cache, manifest_index_cache) = match &dest {
            WriteDestination::Dataset(ds) => (
                ds.metadata_cache.clone(),
                ds.index_cache.clone(),
                ds.manifest_index_cache.clone(),
            ),
            WriteDestination::Uri(uri) => (
                Arc::new(session.metadata_cache.for_dataset(uri)),
                Arc::new(
                    session
                        .index_cache
                        .for_dataset_with_remap_mode(uri, frag_reuse_remap_mode),
                ),
                Arc::new(session.index_cache.for_dataset(uri)),
            ),
        };

        let manifest_naming_scheme = if let Some(ds) = dest.dataset() {
            ds.manifest_location.naming_scheme
        } else if self.enable_v2_manifest_paths {
            ManifestNamingScheme::V2
        } else {
            ManifestNamingScheme::V1
        };

        let use_stable_row_ids = if let Some(ds) = dest.dataset() {
            ds.manifest.uses_stable_row_ids()
        } else {
            self.use_stable_row_ids.unwrap_or(false)
        };
        // Validate storage format matches existing dataset
        if let Some(ds) = dest.dataset()
            && let Some(storage_format) = self.storage_format
        {
            let passed_storage_format =
                DataStorageFormat::new(ConcreteFileVersion::from(storage_format));
            if ds.manifest.data_storage_format != passed_storage_format
                && !matches!(transaction.operation, Operation::Overwrite { .. })
            {
                return Err(Error::invalid_input_source(format!(
                    "Storage format mismatch. Existing dataset uses {:?}, but new data uses {:?}",
                    ds.manifest.data_storage_format,
                    passed_storage_format
                ).into()));
            }
        }

        let manifest_config = ManifestWriteConfig {
            use_stable_row_ids,
            storage_format: self
                .storage_format
                .map(ConcreteFileVersion::from)
                .map(DataStorageFormat::new),
            table_metadata_update: self.table_metadata_update.clone(),
            ..Default::default()
        };

        let (manifest, manifest_location) = if let Some(dataset) = dest.dataset() {
            if self.detached {
                if matches!(manifest_naming_scheme, ManifestNamingScheme::V1) {
                    return Err(Error::not_supported_source(
                        "detached commits cannot be used with v1 manifest paths".into(),
                    ));
                }
                commit_detached_transaction(
                    dataset,
                    object_store.as_ref(),
                    commit_handler.as_ref(),
                    &transaction,
                    &manifest_config,
                    &self.commit_config,
                )
                .await?
            } else {
                commit_transaction(
                    dataset,
                    object_store.as_ref(),
                    commit_handler.as_ref(),
                    &transaction,
                    &manifest_config,
                    &self.commit_config,
                    manifest_naming_scheme,
                    self.affected_rows.as_ref(),
                )
                .await?
            }
        } else if self.detached {
            // I think we may eventually want this, and we can probably handle it, but leaving a TODO for now
            return Err(Error::not_supported_source(
                "detached commits cannot currently be used to create new datasets".into(),
            ));
        } else {
            commit_new_dataset(
                object_store.as_ref(),
                source_store.as_deref(),
                commit_handler.as_ref(),
                &base_path,
                &transaction,
                &manifest_config,
                manifest_naming_scheme,
                metadata_cache.as_ref(),
                session.store_registry(),
            )
            .await?
        };

        info!(
            target: TRACE_DATASET_EVENTS,
            event=DATASET_COMMITTED_EVENT,
            uri=dest.uri(),
            read_version=transaction.read_version,
            committed_version=manifest.version,
            detached=self.detached,
            operation=&transaction.operation.name()
        );

        let fragment_bitmap = Arc::new(manifest.fragments.iter().map(|f| f.id as u32).collect());

        match &self.dest {
            WriteDestination::Dataset(dataset) => Ok(Dataset {
                manifest: Arc::new(manifest),
                manifest_location,
                session,
                fragment_bitmap,
                ..dataset.as_ref().clone()
            }),
            WriteDestination::Uri(uri) => {
                let refs = Refs::new(
                    object_store.clone(),
                    commit_handler.clone(),
                    BranchLocation {
                        path: base_path.clone(),
                        uri: uri.to_string(),
                        branch: manifest.branch.clone(),
                    },
                );

                Ok(Dataset {
                    object_store,
                    base: base_path,
                    uri: uri.to_string(),
                    manifest: Arc::new(manifest),
                    manifest_location,
                    session,
                    commit_handler,
                    refs,
                    index_cache,
                    manifest_index_cache,
                    fragment_bitmap,
                    metadata_cache,
                    file_reader_options: None,
                    frag_reuse_remap_mode,
                    store_params: self.store_params.clone().map(Box::new),
                    base_store_params: None,
                })
            }
        }
    }

    /// Commit a set of transactions as a single new version.
    ///
    /// <div class="warning">
    ///   Only works for append transactions right now. Other kinds of transactions
    ///   will be supported in the future.
    /// </div>
    pub async fn execute_batch(self, transactions: Vec<Transaction>) -> Result<BatchCommitResult> {
        if transactions.is_empty() {
            return Err(Error::invalid_input_source(
                "No transactions to commit".into(),
            ));
        }
        if transactions
            .iter()
            .any(|t| !matches!(t.operation, Operation::Append { .. }))
        {
            return Err(Error::not_supported_source(
                "Only append transactions are supported in batch commits".into(),
            ));
        }

        let read_version = transactions.iter().map(|t| t.read_version).min().unwrap();

        let merged = Transaction {
            uuid: uuid::Uuid::new_v4().hyphenated().to_string(),
            operation: Operation::Append {
                fragments: transactions
                    .iter()
                    .flat_map(|t| match &t.operation {
                        Operation::Append { fragments } => fragments.clone(),
                        _ => unreachable!(),
                    })
                    .collect(),
            },
            read_version,
            tag: None,
            transaction_properties: None,
        };
        let dataset = self.execute(merged.clone()).await?;
        Ok(BatchCommitResult { dataset, merged })
    }
}

pub struct BatchCommitResult {
    pub dataset: Dataset,
    /// The final transaction that was committed.
    pub merged: Transaction,
    // TODO: Reject conflicts that need to be retried.
    // /// Transactions that were rejected due to conflicts.
    // pub rejected: Vec<Transaction>,
}

#[cfg(test)]
mod tests {
    use arrow::array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};

    use lance_io::utils::CachedFileSize;
    use lance_io::{assert_io_eq, assert_io_gt};
    use lance_table::format::{DataFile, Fragment};
    use std::time::Duration;

    use object_store::throttle::ThrottleConfig;

    use crate::utils::test::ThrottledStoreWrapper;

    use crate::dataset::{
        InsertBuilder, MergeInsertBuilder, TRANSACTIONS_DIR, WhenMatched, WhenNotMatched,
        WriteMode, WriteParams,
    };
    use arrow::array::RecordBatchIterator;
    use lance_core::utils::tempfile::TempStrDir;
    use std::collections::{BTreeSet, HashSet};
    use std::ops::Range;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn sample_fragment() -> Fragment {
        let (major_version, minor_version) =
            ConcreteFileVersion::from(LanceFileVersion::Stable).to_data_file_numbers();
        Fragment {
            id: 0,
            files: vec![DataFile {
                path: "file.lance".to_string(),
                fields: Arc::from([0]),
                column_indices: Arc::from([0]),
                file_major_version: major_version,
                file_minor_version: minor_version,
                file_size_bytes: CachedFileSize::new(100),
                base_id: None,
            }],
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: Some(10),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
        }
    }

    fn sample_transaction(read_version: u64) -> Transaction {
        Transaction {
            uuid: uuid::Uuid::new_v4().hyphenated().to_string(),
            operation: Operation::Append {
                fragments: vec![sample_fragment()],
            },
            read_version,
            tag: None,
            transaction_properties: None,
        }
    }

    #[tokio::test]
    async fn test_reuse_session() {
        // Need to use in-memory for accurate IOPS tracking.
        let session = Arc::new(Session::default());
        // Create new dataset
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
        )
        .unwrap();
        let dataset = InsertBuilder::new("memory://test")
            .with_params(&WriteParams {
                session: Some(session.clone()),
                enable_v2_manifest_paths: true,
                ..Default::default()
            })
            .execute(vec![batch])
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        let io_stats = dataset.object_store.as_ref().io_stats_incremental();
        assert_io_gt!(io_stats, read_iops, 0);
        assert_io_gt!(io_stats, write_iops, 0);

        // Commit transaction 5 times
        for i in 0..5 {
            let new_ds = CommitBuilder::new(dataset.clone())
                .execute(sample_transaction(1))
                .await
                .unwrap();
            assert_eq!(new_ds.manifest.version, i + 2);

            // Because we are writing transactions sequentially, and caching them,
            // we shouldn't need to read anything from disk. Except we do need
            // to check for the latest version to see if we need to do conflict
            // resolution.
            let io_stats = dataset.object_store.as_ref().io_stats_incremental();
            assert_io_eq!(io_stats, read_iops, 1, "check latest version, i = {} ", i);
            // Should see 2 IOPs:
            // 1. Write the transaction files
            // 2. Write (conditional put) the manifest
            // (the version hint is only written on non-lexically-ordered stores)
            assert_io_eq!(io_stats, write_iops, 2, "write txn + manifest, i = {}", i);
        }

        // Commit transaction with URI and session
        let new_ds = CommitBuilder::new("memory://test")
            .with_session(dataset.session.clone())
            .execute(sample_transaction(1))
            .await
            .unwrap();
        assert_eq!(new_ds.manifest().version, 7);
        // Session should still be re-used
        // However, the dataset needs to be loaded and the read version checked out.
        // The read version's manifest body is served from the session cache (it
        // was cached when v1 was first created), so the checkout only pays the
        // version-resolution head, not a manifest read.
        let io_stats = dataset.object_store.as_ref().io_stats_incremental();
        assert_io_eq!(io_stats, read_iops, 3, "load dataset + check version");
        assert_io_eq!(io_stats, write_iops, 2, "write txn + manifest");

        // Commit transaction with URI and new session. Re-use the store
        // registry so we see the same store.
        let new_session = Arc::new(Session::new(0, 0, session.store_registry()));
        let new_ds = CommitBuilder::new("memory://test")
            .with_session(new_session)
            .execute(sample_transaction(1))
            .await
            .unwrap();
        assert_eq!(new_ds.manifest().version, 8);
        // Now we have to load all previous transactions.

        let io_stats = dataset.object_store.as_ref().io_stats_incremental();
        assert_io_gt!(io_stats, read_iops, 10);
        assert_io_eq!(io_stats, write_iops, 2, "write txn + manifest");
    }

    #[tokio::test]
    async fn test_commit_iops() {
        // If there's no conflicts, we should be able to commit in 2 io requests:
        // * write txn file (this could be optional one day)
        // * write manifest
        let session = Arc::new(Session::default());
        let write_params = WriteParams {
            session: Some(session.clone()),
            ..Default::default()
        };
        let data = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "a",
                DataType::Int32,
                false,
            )])),
            vec![Arc::new(Int32Array::from(vec![0; 5]))],
        )
        .unwrap();
        let dataset = InsertBuilder::new("memory://")
            .with_params(&write_params)
            .execute(vec![data])
            .await
            .unwrap();

        dataset.object_store.as_ref().io_stats_incremental(); // Reset the stats
        let read_version = dataset.manifest().version;
        let new_ds = CommitBuilder::new(Arc::new(dataset))
            .execute(sample_transaction(read_version))
            .await
            .unwrap();

        // Assert io requests
        let io_stats = new_ds.object_store.as_ref().io_stats_incremental();
        // This could be zero, if we decided to be optimistic. However, that
        // would mean wasted write requests (txn + manifest) if there was
        // a conflict. We choose to be pessimistic for more consistent performance.
        assert_io_eq!(io_stats, read_iops, 1);
        assert_io_eq!(io_stats, write_iops, 2);
        // We can't write them in parallel. The transaction file must exist before
        // we can write the manifest.
        assert_io_eq!(io_stats, num_stages, 3);
    }

    #[tokio::test]
    #[rstest::rstest]
    async fn test_commit_conflict_iops(#[values(true, false)] use_cache: bool) {
        let cache_size = if use_cache { 1_000_000 } else { 0 };
        let session = Arc::new(Session::new(0, cache_size, Default::default()));
        // We need throttled to correctly count num hops. Otherwise, memory store
        // returns synchronously, and each request is 1 hop.
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: ThrottleConfig {
                wait_list_per_call: Duration::from_millis(5),
                wait_get_per_call: Duration::from_millis(5),
                wait_put_per_call: Duration::from_millis(5),
                ..Default::default()
            },
        });
        let write_params = WriteParams {
            store_params: Some(ObjectStoreParams {
                object_store_wrapper: Some(throttled),
                ..Default::default()
            }),
            session: Some(session.clone()),
            ..Default::default()
        };
        let data = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "a",
                DataType::Int32,
                false,
            )])),
            vec![Arc::new(Int32Array::from(vec![0; 5]))],
        )
        .unwrap();
        let mut dataset = InsertBuilder::new("memory://")
            .with_params(&write_params)
            .execute(vec![data])
            .await
            .unwrap();
        let original_dataset = Arc::new(dataset.clone());

        // Create 3 other transactions that happen concurrently.
        let num_other_txns = 3;
        for _ in 0..num_other_txns {
            dataset = CommitBuilder::new(original_dataset.clone())
                .execute(sample_transaction(dataset.manifest().version))
                .await
                .unwrap();
        }
        dataset.object_store.as_ref().io_stats_incremental();

        let new_ds = CommitBuilder::new(original_dataset.clone())
            .execute(sample_transaction(original_dataset.manifest().version))
            .await
            .unwrap();

        let io_stats = new_ds.object_store.as_ref().io_stats_incremental();

        // If there is a conflict with two transaction, the retry should require io requests:
        // * 1 list version
        // * num_other_txns read manifests (cache-able)
        // * num_other_txns read txn files (cache-able)
        // * 1 write txn file
        // * 1 write manifest
        // For total of 3 + 2 * num_other_txns io requests. If we have caching enabled, we can skip 2 * num_other_txns
        // of those. We should be able to read in 5 hops.
        if use_cache {
            assert_io_eq!(io_stats, read_iops, 1); // Just list versions
            assert_io_eq!(io_stats, num_stages, 3);
        } else {
            // We need to read the other manifests and transactions.

            use lance_io::assert_io_lt;
            assert_io_eq!(io_stats, read_iops, 1 + num_other_txns * 2);
            // It's possible to read the txns for some versions before we
            // finish reading later versions and so the entire "read versions
            // and txs" may appear as 1 hop instead of 2.
            assert_io_lt!(io_stats, num_stages, 6);
        }
        assert_io_eq!(io_stats, write_iops, 2); // txn + manifest
    }

    #[test]
    fn test_commit_timeout_default_is_thirty_minutes() {
        let builder = CommitBuilder::new("memory://default-timeout");
        assert_eq!(builder.timeout, Some(DEFAULT_COMMIT_TIMEOUT));
        assert_eq!(DEFAULT_COMMIT_TIMEOUT, Duration::from_secs(1800));
    }

    #[tokio::test]
    async fn test_commit_timeout_zero_rejected() {
        let dataset = Arc::new(
            InsertBuilder::new("memory://test")
                .execute(vec![
                    RecordBatch::try_new(
                        Arc::new(ArrowSchema::new(vec![ArrowField::new(
                            "i",
                            DataType::Int32,
                            false,
                        )])),
                        vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
                    )
                    .unwrap(),
                ])
                .await
                .unwrap(),
        );
        let res = CommitBuilder::new(dataset.clone())
            .with_timeout(Some(Duration::ZERO))
            .execute(sample_transaction(1))
            .await;
        assert!(
            matches!(res, Err(Error::InvalidInput { .. })),
            "got {res:?}"
        );
    }

    #[tokio::test]
    async fn test_commit_timeout_triggers() {
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: ThrottleConfig {
                wait_put_per_call: Duration::from_secs(5),
                ..Default::default()
            },
        });
        let write_params = WriteParams {
            store_params: Some(ObjectStoreParams {
                object_store_wrapper: Some(throttled),
                ..Default::default()
            }),
            ..Default::default()
        };
        let dataset = InsertBuilder::new("memory://timeout")
            .with_params(&write_params)
            .execute(vec![
                RecordBatch::try_new(
                    Arc::new(ArrowSchema::new(vec![ArrowField::new(
                        "i",
                        DataType::Int32,
                        false,
                    )])),
                    vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();

        let res = CommitBuilder::new(Arc::new(dataset))
            .with_timeout(Some(Duration::from_millis(50)))
            .execute(sample_transaction(1))
            .await;
        let err = res.expect_err("commit should time out");
        assert!(matches!(&err, Error::Timeout { .. }), "got {err:?}");
    }

    #[tokio::test]
    async fn test_commit_timeout_applies_to_execute_batch() {
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: ThrottleConfig {
                wait_put_per_call: Duration::from_secs(5),
                ..Default::default()
            },
        });
        let write_params = WriteParams {
            store_params: Some(ObjectStoreParams {
                object_store_wrapper: Some(throttled),
                ..Default::default()
            }),
            ..Default::default()
        };
        let dataset = InsertBuilder::new("memory://batch-timeout")
            .with_params(&write_params)
            .execute(vec![
                RecordBatch::try_new(
                    Arc::new(ArrowSchema::new(vec![ArrowField::new(
                        "i",
                        DataType::Int32,
                        false,
                    )])),
                    vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();

        let res = CommitBuilder::new(Arc::new(dataset))
            .with_timeout(Some(Duration::from_millis(50)))
            .execute_batch(vec![sample_transaction(1)])
            .await;
        let Err(err) = res else {
            panic!("commit should time out");
        };
        assert!(matches!(&err, Error::Timeout { .. }), "got {err:?}");
    }

    /// `with_timeout(None)` must let a commit run unbounded. Uses a throttled
    /// store so the commit takes real wall-clock time — long enough that the
    /// 50ms timeout in `test_commit_timeout_triggers` would have fired.
    #[tokio::test]
    async fn test_commit_timeout_none_disables() {
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: ThrottleConfig {
                wait_put_per_call: Duration::from_millis(200),
                ..Default::default()
            },
        });
        let write_params = WriteParams {
            store_params: Some(ObjectStoreParams {
                object_store_wrapper: Some(throttled),
                ..Default::default()
            }),
            ..Default::default()
        };
        let dataset = InsertBuilder::new("memory://no-timeout")
            .with_params(&write_params)
            .execute(vec![
                RecordBatch::try_new(
                    Arc::new(ArrowSchema::new(vec![ArrowField::new(
                        "i",
                        DataType::Int32,
                        false,
                    )])),
                    vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
                )
                .unwrap(),
            ])
            .await
            .unwrap();

        let new_ds = CommitBuilder::new(Arc::new(dataset))
            .with_timeout(None)
            .execute(sample_transaction(1))
            .await
            .unwrap();
        assert_eq!(new_ds.manifest.version, 2);
    }

    #[tokio::test]
    async fn test_commit_batch() {
        // Create a dataset
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
        )
        .unwrap();
        let dataset = InsertBuilder::new("memory://test")
            .execute(vec![batch])
            .await
            .unwrap();
        let dataset = Arc::new(dataset);

        // Attempting to commit empty gives error
        let res = CommitBuilder::new(dataset.clone())
            .execute_batch(vec![])
            .await;
        assert!(matches!(res, Err(Error::InvalidInput { .. })));

        // Attempting to commit update gives error
        let update_transaction = Transaction {
            uuid: uuid::Uuid::new_v4().hyphenated().to_string(),
            operation: Operation::Update {
                updated_fragments: vec![],
                new_fragments: vec![],
                removed_fragment_ids: vec![],
                fields_modified: vec![],
                compacted_sstables: Vec::new(),
                fields_for_preserving_frag_bitmap: vec![],
                update_mode: None,
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            },
            read_version: 1,
            tag: None,
            transaction_properties: None,
        };
        let res = CommitBuilder::new(dataset.clone())
            .execute_batch(vec![update_transaction])
            .await;
        assert!(matches!(res, Err(Error::NotSupported { .. })));

        // Doing multiple appends includes all.
        let append1 = sample_transaction(1);
        let append2 = sample_transaction(2);
        let mut expected_fragments = vec![];
        if let Operation::Append { fragments } = &append1.operation {
            expected_fragments.extend(fragments.clone());
        }
        if let Operation::Append { fragments } = &append2.operation {
            expected_fragments.extend(fragments.clone());
        }
        let res = CommitBuilder::new(dataset.clone())
            .execute_batch(vec![append1.clone(), append2.clone()])
            .await
            .unwrap();
        let transaction = res.merged;
        assert!(
            matches!(transaction.operation, Operation::Append { fragments } if fragments == expected_fragments)
        );
        assert_eq!(transaction.read_version, 1);
    }

    /// On non-lexically-ordered stores (e.g. S3 Express) a commit should use the
    /// version hint (a few HEAD probes, O(k)) instead of a full O(n) listing.
    #[tokio::test]
    async fn test_commit_uses_version_hint_on_non_lexical_store() {
        // Make `list` artificially slow per entry so a full listing would be
        // obvious; HEAD/GET/PUT stay fast.
        let throttled = Arc::new(ThrottledStoreWrapper {
            config: ThrottleConfig {
                wait_list_per_entry: Duration::from_millis(50),
                wait_get_per_call: Duration::from_millis(1),
                wait_put_per_call: Duration::from_millis(1),
                ..Default::default()
            },
        });
        let session = Arc::new(Session::default());
        let write_params = WriteParams {
            store_params: Some(ObjectStoreParams {
                object_store_wrapper: Some(throttled),
                list_is_lexically_ordered: Some(false),
                ..Default::default()
            }),
            session: Some(session.clone()),
            enable_v2_manifest_paths: true,
            ..Default::default()
        };

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..10_i32))],
        )
        .unwrap();
        let mut dataset = Arc::new(
            InsertBuilder::new("memory://test_version_hint")
                .with_params(&write_params)
                .execute(vec![batch])
                .await
                .unwrap(),
        );

        // Build up many versions so a full listing would be expensive.
        for _ in 0..50 {
            dataset = Arc::new(
                CommitBuilder::new(dataset.clone())
                    .execute(sample_transaction(dataset.manifest().version))
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(dataset.manifest().version, 51);

        dataset.object_store.as_ref().io_stats_incremental();

        let start = std::time::Instant::now();
        let new_ds = CommitBuilder::new(dataset.clone())
            .execute(sample_transaction(dataset.manifest().version))
            .await
            .unwrap();
        let elapsed = start.elapsed();

        // A full listing of ~52 entries at 50ms each would take ~2.6s.
        assert!(
            elapsed < Duration::from_secs(1),
            "commit took {elapsed:?}; the version hint path was likely not used"
        );

        let io_stats = new_ds.object_store.as_ref().io_stats_incremental();
        assert!(
            io_stats.read_iops < 10,
            "read_iops = {}; a full listing was likely used",
            io_stats.read_iops
        );
    }

    /// Table-metadata entry holding the comma-separated ids of the fragments
    /// that [`record_fragments`] has recorded.
    const RECORDED: &str = "recorded_fragments";

    fn id_batch(ids: Range<i32>) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "id",
            DataType::Int32,
            false,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from_iter_values(ids))]).unwrap()
    }

    /// Ten rows per fragment, so a write of 20 rows makes two fragments.
    fn ten_rows_per_fragment(mode: WriteMode) -> WriteParams {
        WriteParams {
            mode,
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            ..Default::default()
        }
    }

    /// Data-file paths of the fragments a prepared transaction adds.
    fn written_paths(transaction: &Transaction) -> HashSet<String> {
        let fragments = match &transaction.operation {
            Operation::Append { fragments } | Operation::Overwrite { fragments, .. } => fragments,
            Operation::Update { new_fragments, .. } => new_fragments,
            other => panic!("unexpected operation {other}"),
        };
        fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
            .collect()
    }

    /// An update that keeps, under [`RECORDED`], the recorded fragments that
    /// the manifest still has, plus the fragments whose data files are in
    /// `written`, by the ids the manifest gives them. `start_empty` drops the
    /// fragments recorded so far.
    fn record_fragments(
        written: HashSet<String>,
        start_empty: bool,
    ) -> impl Fn(&Manifest) -> Result<UpdateMap> + Send + Sync + 'static {
        move |manifest| {
            let mut ids: BTreeSet<u64> = match manifest.table_metadata.get(RECORDED) {
                Some(value) if !start_empty => value
                    .split(',')
                    .filter(|id| !id.is_empty())
                    .map(|id| id.parse().unwrap())
                    .collect(),
                _ => BTreeSet::new(),
            };
            let live: HashSet<u64> = manifest.fragments.iter().map(|f| f.id).collect();
            ids.retain(|id| live.contains(id));
            ids.extend(
                manifest
                    .fragments
                    .iter()
                    .filter(|f| f.files.iter().any(|file| written.contains(&file.path)))
                    .map(|f| f.id),
            );
            let value = ids.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
            Ok(UpdateMap {
                update_entries: vec![(RECORDED.to_string(), value).into()],
                replace: false,
            })
        }
    }

    fn recorded(dataset: &Dataset) -> Vec<u64> {
        dataset.manifest.table_metadata[RECORDED]
            .split(',')
            .filter(|id| !id.is_empty())
            .map(|id| id.parse().unwrap())
            .collect()
    }

    fn fragment_ids(dataset: &Dataset) -> Vec<u64> {
        dataset.manifest.fragments.iter().map(|f| f.id).collect()
    }

    /// A new table in `dir` with fragments 0 and 1, both recorded by the
    /// commit that creates it.
    ///
    /// A directory rather than `memory://`: the commit that creates a
    /// `memory://` table does not see the data files that the separate
    /// `InsertBuilder` wrote.
    async fn table_with_recorded_fragments(dir: &TempStrDir) -> Arc<Dataset> {
        let transaction = InsertBuilder::new(dir)
            .with_params(&ten_rows_per_fragment(WriteMode::Create))
            .execute_uncommitted(vec![id_batch(0..20)])
            .await
            .unwrap();
        let written = written_paths(&transaction);
        let dataset = CommitBuilder::new(dir)
            .with_table_metadata_update(record_fragments(written, false))
            .execute(transaction)
            .await
            .unwrap();
        assert_eq!(recorded(&dataset), vec![0, 1]);
        Arc::new(dataset)
    }

    #[derive(Debug, Clone, Copy)]
    enum WriteKind {
        Append,
        MergeInsert,
        Overwrite,
    }

    #[rstest::rstest]
    #[case::append(WriteKind::Append, vec![0, 1, 2, 3])]
    // Upserting ids 0..10 rewrites fragment 0 whole, so it is removed.
    #[case::merge_insert(WriteKind::MergeInsert, vec![1, 2])]
    // An overwrite numbers its fragments from 0 again; writing three tells
    // them apart from the two the table was created with.
    #[case::overwrite(WriteKind::Overwrite, vec![0, 1, 2])]
    #[tokio::test]
    async fn test_table_metadata_update_records_assigned_ids(
        #[case] kind: WriteKind,
        #[case] expected_ids: Vec<u64>,
    ) {
        let dir = TempStrDir::default();
        let dataset = table_with_recorded_fragments(&dir).await;

        let (transaction, affected_rows) = match kind {
            WriteKind::Append | WriteKind::Overwrite => {
                let (mode, ids) = match kind {
                    WriteKind::Append => (WriteMode::Append, 20..40),
                    _ => (WriteMode::Overwrite, 20..50),
                };
                let transaction = InsertBuilder::new(dataset.clone())
                    .with_params(&ten_rows_per_fragment(mode))
                    .execute_uncommitted(vec![id_batch(ids)])
                    .await
                    .unwrap();
                (transaction, None)
            }
            WriteKind::MergeInsert => {
                let batch = id_batch(0..10);
                let schema = batch.schema();
                let uncommitted =
                    MergeInsertBuilder::try_new(dataset.clone(), vec!["id".to_string()])
                        .unwrap()
                        .when_matched(WhenMatched::UpdateAll)
                        .when_not_matched(WhenNotMatched::InsertAll)
                        .try_build()
                        .unwrap()
                        .execute_uncommitted(RecordBatchIterator::new(vec![Ok(batch)], schema))
                        .await
                        .unwrap();
                (uncommitted.transaction, uncommitted.affected_rows)
            }
        };
        let written = written_paths(&transaction);
        let start_empty = matches!(kind, WriteKind::Overwrite);

        let mut builder = CommitBuilder::new(dataset)
            .with_table_metadata_update(record_fragments(written, start_empty));
        if let Some(affected_rows) = affected_rows {
            builder = builder.with_affected_rows(affected_rows);
        }
        let dataset = builder.execute(transaction).await.unwrap();

        assert_eq!(fragment_ids(&dataset), expected_ids);
        assert_eq!(recorded(&dataset), expected_ids);
    }

    #[tokio::test]
    async fn test_table_metadata_update_sees_transaction_metadata_updates() {
        let dir = TempStrDir::default();
        let dataset = table_with_recorded_fragments(&dir).await;
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::UpdateConfig {
                config_updates: None,
                table_metadata_updates: Some(UpdateMap {
                    update_entries: vec![("shared", "from_transaction").into()],
                    replace: false,
                }),
                schema_metadata_updates: None,
                field_metadata_updates: HashMap::new(),
            },
            None,
        );

        let dataset = CommitBuilder::new(dataset)
            .with_table_metadata_update(|manifest| {
                let seen = manifest.table_metadata.get("shared").cloned();
                Ok(UpdateMap {
                    update_entries: vec![
                        ("seen_by_update".to_string(), seen).into(),
                        ("shared", "from_update").into(),
                    ],
                    replace: false,
                })
            })
            .execute(transaction)
            .await
            .unwrap();

        let table_metadata = &dataset.manifest.table_metadata;
        assert_eq!(table_metadata["seen_by_update"], "from_transaction");
        assert_eq!(table_metadata["shared"], "from_update");
        assert_eq!(recorded(&dataset), vec![0, 1]);
    }

    /// A commit whose first attempt loses the race to another writer calls the
    /// update again, on the version that writer committed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_table_metadata_update_reruns_after_lost_race() {
        let dir = TempStrDir::default();
        let dataset = table_with_recorded_fragments(&dir).await;
        let prepare_append = |ids: Range<i32>| {
            let dataset = dataset.clone();
            async move {
                InsertBuilder::new(dataset)
                    .with_params(&ten_rows_per_fragment(WriteMode::Append))
                    .execute_uncommitted(vec![id_batch(ids)])
                    .await
                    .unwrap()
            }
        };
        let slow = prepare_append(20..40).await;
        let fast = prepare_append(40..60).await;

        // The slow commit's first call to its update waits until the fast
        // commit has landed, so its first attempt loses the race.
        let calls = Arc::new(AtomicUsize::new(0));
        let (entered_sender, entered) = std::sync::mpsc::channel();
        let (resume, resume_receiver) = std::sync::mpsc::channel::<()>();
        let resume_receiver = Mutex::new(resume_receiver);
        let record_slow = record_fragments(written_paths(&slow), false);
        let update_calls = calls.clone();
        let slow_commit = tokio::spawn(
            CommitBuilder::new(dataset.clone())
                .with_table_metadata_update(move |manifest| {
                    if update_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        entered_sender.send(()).unwrap();
                        resume_receiver
                            .lock()
                            .unwrap()
                            .recv_timeout(Duration::from_secs(60))
                            .unwrap();
                    }
                    record_slow(manifest)
                })
                .execute(slow),
        );

        entered.recv_timeout(Duration::from_secs(60)).unwrap();
        let fast_written = written_paths(&fast);
        let after_fast = CommitBuilder::new(dataset.clone())
            .with_table_metadata_update(record_fragments(fast_written, false))
            .execute(fast)
            .await
            .unwrap();
        assert_eq!(recorded(&after_fast), vec![0, 1, 2, 3]);
        resume.send(()).unwrap();

        let after_slow = slow_commit.await.unwrap().unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(after_slow.manifest.version, after_fast.manifest.version + 1);
        assert_eq!(fragment_ids(&after_slow), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(recorded(&after_slow), vec![0, 1, 2, 3, 4, 5]);
    }

    #[rstest::rstest]
    #[case::existing_table(false)]
    #[case::new_table(true)]
    #[tokio::test]
    async fn test_table_metadata_update_error_fails_commit(#[case] new_table: bool) {
        let dir = TempStrDir::default();
        let (builder, transaction) = if new_table {
            let transaction = InsertBuilder::new(&dir)
                .with_params(&ten_rows_per_fragment(WriteMode::Create))
                .execute_uncommitted(vec![id_batch(0..20)])
                .await
                .unwrap();
            (CommitBuilder::new(&dir), transaction)
        } else {
            let dataset = table_with_recorded_fragments(&dir).await;
            let transaction = InsertBuilder::new(dataset.clone())
                .with_params(&ten_rows_per_fragment(WriteMode::Append))
                .execute_uncommitted(vec![id_batch(20..40)])
                .await
                .unwrap();
            (CommitBuilder::new(dataset), transaction)
        };
        let transaction_files = transaction_file_count(&dir);

        let error = builder
            .with_table_metadata_update(|_| Err(Error::invalid_input("update failed")))
            .execute(transaction)
            .await
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("update failed"), "{error}");
        // The failed commit leaves neither a version nor a transaction file.
        assert_eq!(transaction_file_count(&dir), transaction_files);
        let opened = Dataset::open(dir.as_str()).await;
        if new_table {
            assert!(opened.is_err());
        } else {
            assert_eq!(opened.unwrap().manifest.version, 1);
        }
    }

    fn transaction_file_count(dir: &TempStrDir) -> usize {
        std::fs::read_dir(std::path::Path::new(dir.as_str()).join(TRANSACTIONS_DIR))
            .map(|entries| entries.count())
            .unwrap_or(0)
    }

    /// A restore writes the restored version's fragments and table metadata,
    /// and that is what the update sees.
    #[tokio::test]
    async fn test_table_metadata_update_sees_restored_version() {
        let dir = TempStrDir::default();
        let dataset = table_with_recorded_fragments(&dir).await;
        let transaction = InsertBuilder::new(dataset.clone())
            .with_params(&ten_rows_per_fragment(WriteMode::Append))
            .execute_uncommitted(vec![id_batch(20..40)])
            .await
            .unwrap();
        let written = written_paths(&transaction);
        let dataset = CommitBuilder::new(dataset)
            .with_table_metadata_update(record_fragments(written, false))
            .execute(transaction)
            .await
            .unwrap();
        assert_eq!(recorded(&dataset), vec![0, 1, 2, 3]);

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_by_update = seen.clone();
        let restore = Transaction::new(
            dataset.manifest.version,
            Operation::Restore { version: 1 },
            None,
        );
        let restored = CommitBuilder::new(Arc::new(dataset))
            .with_table_metadata_update(move |manifest| {
                seen_by_update.lock().unwrap().push((
                    manifest.version,
                    manifest.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
                    manifest.table_metadata.get(RECORDED).cloned(),
                ));
                Ok(UpdateMap {
                    update_entries: vec![("restore_seen", "yes").into()],
                    replace: false,
                })
            })
            .execute(restore)
            .await
            .unwrap();

        assert_eq!(
            *seen.lock().unwrap(),
            vec![(3, vec![0, 1], Some("0,1".to_string()))]
        );
        assert_eq!(restored.manifest.version, 3);
        assert_eq!(recorded(&restored), vec![0, 1]);
        assert_eq!(restored.manifest.table_metadata["restore_seen"], "yes");
    }

    #[tokio::test]
    async fn test_table_metadata_update_applies_to_detached_commit() {
        let dir = TempStrDir::default();
        let dataset = table_with_recorded_fragments(&dir).await;
        let transaction = InsertBuilder::new(dataset.clone())
            .with_params(&ten_rows_per_fragment(WriteMode::Append))
            .execute_uncommitted(vec![id_batch(20..40)])
            .await
            .unwrap();
        let written = written_paths(&transaction);

        let detached = CommitBuilder::new(dataset)
            .with_detached(true)
            .with_table_metadata_update(record_fragments(written, false))
            .execute(transaction)
            .await
            .unwrap();

        assert!(is_detached_version(detached.manifest.version));
        assert_eq!(recorded(&detached), vec![0, 1, 2, 3]);
    }

    /// Records the ids of all the manifest's fragments under [`RECORDED`].
    fn record_all_fragments(manifest: &Manifest) -> Result<UpdateMap> {
        let ids: Vec<String> = manifest
            .fragments
            .iter()
            .map(|f| f.id.to_string())
            .collect();
        Ok(UpdateMap {
            update_entries: vec![(RECORDED.to_string(), ids.join(",")).into()],
            replace: false,
        })
    }

    #[tokio::test]
    async fn test_insert_builder_table_metadata_update_on_append() {
        let dir = TempStrDir::default();
        let dataset = table_with_recorded_fragments(&dir).await;

        let dataset = InsertBuilder::new(dataset)
            .with_params(&ten_rows_per_fragment(WriteMode::Append))
            .with_table_metadata_update(record_all_fragments)
            .execute(vec![id_batch(20..40)])
            .await
            .unwrap();

        assert_eq!(dataset.manifest.version, 2);
        assert_eq!(recorded(&dataset), vec![0, 1, 2, 3]);
    }

    /// An overwrite through a path: the update sees the replaced table's
    /// metadata and the new fragments numbered from 0, and drops the entry.
    #[tokio::test]
    async fn test_insert_builder_table_metadata_update_on_overwrite_stream() {
        let dir = TempStrDir::default();
        table_with_recorded_fragments(&dir).await;

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_by_update = seen.clone();
        let batch = id_batch(20..50);
        let schema = batch.schema();
        let dataset = InsertBuilder::new(&dir)
            .with_params(&ten_rows_per_fragment(WriteMode::Overwrite))
            .with_table_metadata_update(move |manifest| {
                seen_by_update.lock().unwrap().push((
                    manifest.table_metadata.get(RECORDED).cloned(),
                    manifest.fragments.iter().map(|f| f.id).collect::<Vec<_>>(),
                ));
                Ok(UpdateMap {
                    update_entries: vec![(RECORDED, None).into()],
                    replace: false,
                })
            })
            .execute_stream(RecordBatchIterator::new(vec![Ok(batch)], schema))
            .await
            .unwrap();

        assert_eq!(
            *seen.lock().unwrap(),
            vec![(Some("0,1".to_string()), vec![0, 1, 2])]
        );
        assert_eq!(dataset.manifest.version, 2);
        assert!(!dataset.manifest.table_metadata.contains_key(RECORDED));
    }

    #[tokio::test]
    async fn test_insert_builder_table_metadata_update_error_fails_insert() {
        let dir = TempStrDir::default();
        table_with_recorded_fragments(&dir).await;
        let transaction_files = transaction_file_count(&dir);

        let error = InsertBuilder::new(&dir)
            .with_params(&ten_rows_per_fragment(WriteMode::Append))
            .with_table_metadata_update(|_| Err(Error::invalid_input("update failed")))
            .execute(vec![id_batch(20..40)])
            .await
            .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("update failed"), "{error}");
        assert_eq!(transaction_file_count(&dir), transaction_files);
        let dataset = Dataset::open(dir.as_str()).await.unwrap();
        assert_eq!(dataset.manifest.version, 1);
    }

    /// The uncommitted variants refuse an update before they write anything,
    /// since the commit that would run it is not theirs.
    #[rstest::rstest]
    #[case::batches(false)]
    #[case::stream(true)]
    #[tokio::test]
    async fn test_insert_builder_table_metadata_update_refused_uncommitted(#[case] stream: bool) {
        let dir = TempStrDir::default();
        let params = ten_rows_per_fragment(WriteMode::Create);
        let builder = InsertBuilder::new(&dir)
            .with_params(&params)
            .with_table_metadata_update(record_all_fragments);

        let batch = id_batch(0..20);
        let error = if stream {
            let schema = batch.schema();
            builder
                .execute_uncommitted_stream(RecordBatchIterator::new(vec![Ok(batch)], schema))
                .await
        } else {
            builder.execute_uncommitted(vec![batch]).await
        }
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("with_table_metadata_update"),
            "{error}"
        );
        assert!(!std::path::Path::new(dir.as_str()).join("data").exists());
    }
}
