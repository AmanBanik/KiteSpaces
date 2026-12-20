//! Priority scheduling queue for background PDF tile rasterization requests.
//!
//! Requests are ordered by [`TilePriority`] (`Visible` before `PrefetchNear` before
//! `PrefetchOuter`) and FIFO within each priority tier, with deduplication by
//! [`TileKey`].

use std::collections::{BTreeMap, HashMap, VecDeque};

use kite_core_types::{DocId, PageIndex, RenderPreset, RenderRequest, TileKey, TilePriority};

/// Deduplicating priority queue for [`RenderRequest`] work items.
///
/// Guarantees at most one pending request per [`TileKey`]. Re-queueing an already
/// pending tile upgrades its [`TilePriority`] in place if the new request is more
/// urgent and updates its [`RenderPreset`](kite_core_types::RenderPreset) when changed.
#[derive(Debug, Default)]
pub struct TilePriorityQueue {
    entries: HashMap<TileKey, RenderRequest>,
    buckets: BTreeMap<TilePriority, VecDeque<TileKey>>,
}

impl TilePriorityQueue {
    /// Creates an empty tile priority queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of deduplicated requests currently waiting in the queue.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no render requests are queued.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if a request for `key` is currently queued.
    pub fn contains(&self, key: &TileKey) -> bool {
        self.entries.contains_key(key)
    }

    /// Returns a reference to the next request that would be popped without removing it.
    pub fn peek_next(&self) -> Option<&RenderRequest> {
        let (_, queue) = self.buckets.iter().next()?;
        let key = queue.front()?;
        self.entries.get(key)
    }

    /// Enqueues a [`RenderRequest`], deduplicating by [`TileKey`].
    ///
    /// If `req.key` is already queued:
    /// - If `req.priority` is strictly more urgent (`req.priority < existing.priority`),
    ///   it is promoted to the higher-priority tier and its `preset` is updated.
    /// - Otherwise its tier is preserved (never downgraded) and `preset` is updated
    ///   in place if `req.preset` differs.
    pub fn push(&mut self, req: RenderRequest) {
        if let Some(existing) = self.entries.get_mut(&req.key) {
            let old_priority = existing.priority;
            if req.priority < old_priority {
                existing.priority = req.priority;
                existing.preset = req.preset;
                if let Some(old_bucket) = self.buckets.get_mut(&old_priority) {
                    old_bucket.retain(|k| k != &req.key);
                    if old_bucket.is_empty() {
                        self.buckets.remove(&old_priority);
                    }
                }
                self.buckets
                    .entry(req.priority)
                    .or_default()
                    .push_back(req.key);
            } else if existing.preset != req.preset {
                existing.preset = req.preset;
            }
            return;
        }

        self.entries.insert(req.key, req);
        self.buckets
            .entry(req.priority)
            .or_default()
            .push_back(req.key);
    }

    /// Pops the highest-urgency [`RenderRequest`] (lowest [`TilePriority`]),
    /// preserving FIFO order within the same priority tier.
    pub fn pop_next(&mut self) -> Option<RenderRequest> {
        loop {
            let (&priority, queue) = self.buckets.iter_mut().next()?;
            let Some(key) = queue.pop_front() else {
                self.buckets.remove(&priority);
                continue;
            };
            if queue.is_empty() {
                self.buckets.remove(&priority);
            }
            if let Some(req) = self.entries.remove(&key) {
                return Some(req);
            }
        }
    }

    /// Cancels all queued requests for `doc_id` whose `page_index` falls outside
    /// `[min_visible_page - radius, max_visible_page + radius]`.
    ///
    /// Returns the number of cancelled requests.
    pub fn cancel_outside_window(
        &mut self,
        doc_id: DocId,
        min_visible_page: PageIndex,
        max_visible_page: PageIndex,
        radius: u32,
    ) -> usize {
        let (min_page, max_page) = if min_visible_page <= max_visible_page {
            (min_visible_page, max_visible_page)
        } else {
            (max_visible_page, min_visible_page)
        };
        let low = min_page.saturating_sub(radius);
        let high = max_page.saturating_add(radius);

        self.cancel_where(|key| {
            key.doc_id == doc_id && (key.page_index < low || key.page_index > high)
        })
    }

    /// Cancels all queued requests for `doc_id` whose `zoom_pct` or `preset` differs from
    /// `(keep_zoom_pct, keep_preset)`.
    ///
    /// Returns the number of cancelled requests.
    pub fn cancel_stale_scale_for_doc(
        &mut self,
        doc_id: DocId,
        keep_zoom_pct: u16,
        keep_preset: RenderPreset,
    ) -> usize {
        self.cancel_where(|key| {
            key.doc_id == doc_id && (key.zoom_pct != keep_zoom_pct || key.preset != keep_preset)
        })
    }

    /// Cancels all queued requests belonging to `doc_id`.
    ///
    /// Returns the number of cancelled requests.
    pub fn cancel_doc(&mut self, doc_id: DocId) -> usize {
        self.cancel_where(|key| key.doc_id == doc_id)
    }

    /// Removes all queued requests across all documents.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.buckets.clear();
    }

    fn cancel_where<F>(&mut self, mut should_cancel: F) -> usize
    where
        F: FnMut(&TileKey) -> bool,
    {
        let before = self.entries.len();
        self.entries.retain(|key, _| !should_cancel(key));
        let removed = before.saturating_sub(self.entries.len());
        if removed > 0 {
            self.buckets.retain(|_, queue| {
                queue.retain(|key| self.entries.contains_key(key));
                !queue.is_empty()
            });
        }
        removed
    }
}

#[cfg(test)]
mod tests {
    use kite_core_types::RenderPreset;

    use super::*;

    fn make_req(
        doc_id: DocId,
        page_index: PageIndex,
        tile_x: u16,
        priority: TilePriority,
        preset: RenderPreset,
    ) -> RenderRequest {
        RenderRequest {
            key: TileKey {
                doc_id,
                page_index,
                tile_x,
                tile_y: 0,
                zoom_pct: 100,
                preset,
            },
            priority,
            preset,
        }
    }

    #[test]
    fn orders_by_priority_and_fifo_within_tier() {
        let mut queue = TilePriorityQueue::new();
        assert!(queue.is_empty(), "new queue should start empty");

        let outer = make_req(
            1,
            3,
            0,
            TilePriority::PrefetchOuter,
            RenderPreset::TypedAcademic,
        );
        let near_a = make_req(
            1,
            2,
            0,
            TilePriority::PrefetchNear,
            RenderPreset::TypedAcademic,
        );
        let visible_a = make_req(1, 1, 0, TilePriority::Visible, RenderPreset::TypedAcademic);
        let visible_b = make_req(1, 1, 1, TilePriority::Visible, RenderPreset::TypedAcademic);
        let near_b = make_req(
            1,
            2,
            1,
            TilePriority::PrefetchNear,
            RenderPreset::TypedAcademic,
        );

        queue.push(outer);
        queue.push(near_a);
        queue.push(visible_a);
        queue.push(visible_b);
        queue.push(near_b);

        assert_eq!(queue.len(), 5, "all five distinct tiles must be queued");
        assert_eq!(
            queue.peek_next(),
            Some(&visible_a),
            "peek should match first visible tile"
        );

        assert_eq!(
            queue.pop_next(),
            Some(visible_a),
            "first visible tile pops first"
        );
        assert_eq!(
            queue.pop_next(),
            Some(visible_b),
            "second visible tile pops second"
        );
        assert_eq!(
            queue.pop_next(),
            Some(near_a),
            "first near prefetch pops third"
        );
        assert_eq!(
            queue.pop_next(),
            Some(near_b),
            "second near prefetch pops fourth"
        );
        assert_eq!(queue.pop_next(), Some(outer), "outer prefetch pops last");
        assert_eq!(queue.pop_next(), None, "queue should now be empty");
        assert!(queue.is_empty(), "queue must report empty after draining");
    }

    #[test]
    fn deduplicates_and_upgrades_priority_and_preset_in_place() {
        let mut queue = TilePriorityQueue::new();

        let key_a = TileKey {
            doc_id: 1,
            page_index: 0,
            tile_x: 0,
            tile_y: 0,
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
        };
        let key_b = TileKey {
            doc_id: 1,
            page_index: 0,
            tile_x: 1,
            tile_y: 0,
            zoom_pct: 100,
            preset: RenderPreset::TypedAcademic,
        };

        // Queue key_a as PrefetchOuter, then key_b as PrefetchNear
        queue.push(RenderRequest {
            key: key_a,
            priority: TilePriority::PrefetchOuter,
            preset: RenderPreset::TypedAcademic,
        });
        queue.push(RenderRequest {
            key: key_b,
            priority: TilePriority::PrefetchNear,
            preset: RenderPreset::TypedAcademic,
        });

        // Update key_b preset at same priority -> keeps position and updates preset
        queue.push(RenderRequest {
            key: key_b,
            priority: TilePriority::PrefetchNear,
            preset: RenderPreset::PresentationGraphics,
        });
        assert_eq!(
            queue.len(),
            2,
            "duplicate key must not increase queue length"
        );

        // Attempt downgrade of key_b -> priority must NOT downgrade to PrefetchOuter
        queue.push(RenderRequest {
            key: key_b,
            priority: TilePriority::PrefetchOuter,
            preset: RenderPreset::PresentationGraphics,
        });

        // Upgrade key_a to Visible with ScannedNotes preset -> overtakes key_b
        queue.push(RenderRequest {
            key: key_a,
            priority: TilePriority::Visible,
            preset: RenderPreset::ScannedNotes,
        });
        assert_eq!(queue.len(), 2, "upgraded key must still be deduplicated");

        let first = queue.pop_next();
        assert_eq!(
            first,
            Some(RenderRequest {
                key: key_a,
                priority: TilePriority::Visible,
                preset: RenderPreset::ScannedNotes,
            }),
            "upgraded key_a must pop first with new priority and preset"
        );

        let second = queue.pop_next();
        assert_eq!(
            second,
            Some(RenderRequest {
                key: key_b,
                priority: TilePriority::PrefetchNear,
                preset: RenderPreset::PresentationGraphics,
            }),
            "key_b must retain PrefetchNear priority and updated preset"
        );
    }

    #[test]
    fn cancels_outside_window_and_by_doc() {
        let mut queue = TilePriorityQueue::new();

        for page in 0..8 {
            queue.push(make_req(
                1,
                page,
                0,
                TilePriority::Visible,
                RenderPreset::TypedAcademic,
            ));
        }
        queue.push(make_req(
            2,
            0,
            0,
            TilePriority::Visible,
            RenderPreset::TypedAcademic,
        ));
        queue.push(make_req(
            2,
            10,
            0,
            TilePriority::PrefetchOuter,
            RenderPreset::TypedAcademic,
        ));

        // Window for doc 1: visible [3, 4] with radius 1 -> keep pages 2..=5 (4 pages), cancel 0,1,6,7 (4)
        let cancelled = queue.cancel_outside_window(1, 3, 4, 1);
        assert_eq!(
            cancelled, 4,
            "should cancel exactly pages 0, 1, 6, 7 of doc 1"
        );
        assert_eq!(
            queue.len(),
            6,
            "4 pages of doc 1 plus 2 tiles of doc 2 should remain"
        );

        for page in [0, 1, 6, 7] {
            let key = TileKey {
                doc_id: 1,
                page_index: page,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            };
            assert!(
                !queue.contains(&key),
                "cancelled page {page} must not remain queued"
            );
        }

        // Doc 2 must remain untouched by doc 1 window cancellation
        let doc2_cancelled = queue.cancel_doc(2);
        assert_eq!(
            doc2_cancelled, 2,
            "should cancel both queued tiles for doc 2"
        );
        assert_eq!(queue.len(), 4, "only doc 1 window tiles should remain");

        queue.clear();
        assert!(queue.is_empty(), "clear must empty the queue");
    }

    #[test]
    fn cancels_stale_scale_and_separates_presets_in_queue() {
        let mut queue = TilePriorityQueue::new();

        let doc1_100_typed = RenderRequest {
            key: TileKey {
                doc_id: 1,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        };
        let doc1_100_slides = RenderRequest {
            key: TileKey {
                doc_id: 1,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::PresentationGraphics,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::PresentationGraphics,
        };
        let doc1_150_slides = RenderRequest {
            key: TileKey {
                doc_id: 1,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 150,
                preset: RenderPreset::PresentationGraphics,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::PresentationGraphics,
        };
        let doc2_100_typed = RenderRequest {
            key: TileKey {
                doc_id: 2,
                page_index: 0,
                tile_x: 0,
                tile_y: 0,
                zoom_pct: 100,
                preset: RenderPreset::TypedAcademic,
            },
            priority: TilePriority::Visible,
            preset: RenderPreset::TypedAcademic,
        };

        queue.push(doc1_100_typed);
        queue.push(doc1_100_slides);
        queue.push(doc1_150_slides);
        queue.push(doc2_100_typed);
        assert_eq!(
            queue.len(),
            4,
            "distinct presets and zooms must not collide"
        );

        let cancelled =
            queue.cancel_stale_scale_for_doc(1, 150, RenderPreset::PresentationGraphics);
        assert_eq!(
            cancelled, 2,
            "should cancel doc1 100% typed and 100% slides requests"
        );
        assert_eq!(queue.len(), 2);
        assert!(queue.contains(&doc1_150_slides.key));
        assert!(queue.contains(&doc2_100_typed.key));
    }

    #[test]
    fn handles_inverted_window_and_requeue_after_pop() {
        let mut queue = TilePriorityQueue::new();
        let req = make_req(1, 0, 0, TilePriority::Visible, RenderPreset::TypedAcademic);
        queue.push(req);
        assert_eq!(queue.pop_next(), Some(req), "first pop returns req");
        assert!(queue.is_empty(), "queue empty after pop");

        // Re-queueing after pop must work cleanly
        queue.push(req);
        queue.push(make_req(
            1,
            10,
            0,
            TilePriority::PrefetchOuter,
            RenderPreset::TypedAcademic,
        ));
        let cancelled = queue.cancel_outside_window(1, 2, 0, 2);
        assert_eq!(cancelled, 1, "inverted window keeps 0..=4 and cancels 10");
        assert_eq!(queue.len(), 1, "only page 0 remains");
    }

    #[test]
    fn prioritizes_visible_before_mipmap_before_prefetch_tiers() {
        let mut queue = TilePriorityQueue::new();
        let outer = make_req(
            1,
            4,
            0,
            TilePriority::PrefetchOuter,
            RenderPreset::TypedAcademic,
        );
        let near = make_req(
            1,
            2,
            0,
            TilePriority::PrefetchNear,
            RenderPreset::TypedAcademic,
        );
        let mipmap = make_req(1, 1, 0, TilePriority::Mipmap, RenderPreset::TypedAcademic);
        let visible = make_req(1, 0, 0, TilePriority::Visible, RenderPreset::TypedAcademic);

        queue.push(outer);
        queue.push(near);
        queue.push(mipmap);
        queue.push(visible);

        assert_eq!(queue.pop_next(), Some(visible));
        assert_eq!(queue.pop_next(), Some(mipmap));
        assert_eq!(queue.pop_next(), Some(near));
        assert_eq!(queue.pop_next(), Some(outer));
        assert_eq!(queue.pop_next(), None);
    }
}
