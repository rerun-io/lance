// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! An accumulation queue accumulates arrays until we have enough data to flush.

use arrow_array::ArrayRef;
use lance_arrow::deepcopy::deep_copy_array;
use log::{debug, trace};

#[derive(Debug)]
pub struct AccumulationQueue {
    cache_bytes: u64,
    keep_original_array: bool,
    buffered_arrays: Vec<ArrayRef>,
    current_bytes: u64,
    // Row number of the first item in buffered_arrays, reset on flush
    row_number: u64,
    // Number of top level rows represented in buffered_arrays, reset on flush
    num_rows: u64,
    // This is only for logging / debugging purposes
    column_index: u32,
}

impl AccumulationQueue {
    pub fn new(cache_bytes: u64, column_index: u32, keep_original_array: bool) -> Self {
        Self {
            cache_bytes,
            buffered_arrays: Vec::new(),
            current_bytes: 0,
            column_index,
            keep_original_array,
            row_number: u64::MAX,
            num_rows: 0,
        }
    }

    /// Adds an array to the queue, if there is enough data then the queue is flushed
    /// and returned
    pub fn insert(
        &mut self,
        array: ArrayRef,
        row_number: u64,
        num_rows: u64,
    ) -> Option<(Vec<ArrayRef>, u64, u64)> {
        self.insert_with_extra_bytes(array, row_number, num_rows, 0, 0)
    }

    /// Like [`Self::insert`], but also charges the rep/def serialization workspace the
    /// array brings to the page budget: `coalesce_extra_bytes` when it joins buffered
    /// arrays, `standalone_extra_bytes` when it starts a page.
    pub(crate) fn insert_with_extra_bytes(
        &mut self,
        array: ArrayRef,
        row_number: u64,
        num_rows: u64,
        coalesce_extra_bytes: u64,
        standalone_extra_bytes: u64,
    ) -> Option<(Vec<ArrayRef>, u64, u64)> {
        let extra_bytes = if self.buffered_arrays.is_empty() {
            standalone_extra_bytes
        } else {
            coalesce_extra_bytes
        };
        if self.row_number == u64::MAX {
            self.row_number = row_number;
        }
        self.num_rows += num_rows;
        self.current_bytes = self
            .current_bytes
            .saturating_add(array.get_array_memory_size() as u64)
            .saturating_add(extra_bytes);
        if self.current_bytes > self.cache_bytes {
            debug!(
                "Flushing column {} page of size {} bytes (unencoded)",
                self.column_index, self.current_bytes
            );
            // Push into buffered_arrays without copy since we are about to flush anyways
            self.buffered_arrays.push(array);
            self.current_bytes = 0;
            let row_number = self.row_number;
            self.row_number = u64::MAX;
            let num_rows = self.num_rows;
            self.num_rows = 0;
            Some((
                std::mem::take(&mut self.buffered_arrays),
                row_number,
                num_rows,
            ))
        } else {
            trace!(
                "Accumulating data for column {}.  Now at {} bytes",
                self.column_index, self.current_bytes
            );
            if self.keep_original_array {
                self.buffered_arrays.push(array);
            } else {
                self.buffered_arrays.push(deep_copy_array(array.as_ref()))
            }
            None
        }
    }

    pub fn flush(&mut self) -> Option<(Vec<ArrayRef>, u64, u64)> {
        if self.buffered_arrays.is_empty() {
            trace!(
                "No final flush since no data at column {}",
                self.column_index
            );
            None
        } else {
            trace!(
                "Final flush of column {} which has {} bytes",
                self.column_index, self.current_bytes
            );
            self.current_bytes = 0;
            let row_number = self.row_number;
            self.row_number = u64::MAX;
            let num_rows = self.num_rows;
            self.num_rows = 0;
            Some((
                std::mem::take(&mut self.buffered_arrays),
                row_number,
                num_rows,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int32Array};

    use super::AccumulationQueue;

    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;

    fn empty() -> ArrayRef {
        Arc::new(Int32Array::from(Vec::<i32>::new()))
    }

    #[test]
    fn test_value_less_arrays_never_flush_without_extra_bytes() {
        let mut queue = AccumulationQueue::new(MIB, 0, true);
        for i in 0..1000 {
            assert!(queue.insert(empty(), i, 1).is_none());
        }
        assert_eq!(queue.flush().unwrap().2, 1000);
    }

    #[test]
    fn test_extra_bytes_flush_value_less_arrays() {
        let mut queue = AccumulationQueue::new(MIB, 0, true);
        let mut pages = Vec::new();
        for i in 0..10 {
            if let Some(page) = queue.insert_with_extra_bytes(empty(), i, 1, 300 * KIB, 300 * KIB) {
                pages.push(page);
            }
        }
        // 300 KiB per array against a 1 MiB budget: a page every fourth array.
        assert_eq!(
            pages.iter().map(|p| (p.1, p.2)).collect::<Vec<_>>(),
            [(0, 4), (4, 4)]
        );
        assert_eq!(queue.flush().map(|p| (p.1, p.2)), Some((8, 2)));
    }

    #[test]
    fn test_standalone_extra_bytes_charged_when_starting_a_page() {
        let mut queue = AccumulationQueue::new(MIB, 0, true);
        assert!(
            queue
                .insert_with_extra_bytes(empty(), 0, 1, 0, 2 * MIB)
                .is_some()
        );
        assert!(queue.insert_with_extra_bytes(empty(), 1, 1, 0, 0).is_none());
        assert!(
            queue
                .insert_with_extra_bytes(empty(), 2, 1, 2 * MIB, 0)
                .is_some()
        );
    }
}
