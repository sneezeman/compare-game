"""
Partial merge-sort tournament to identify top-3 epochs.
Supports undo via an explicit state stack.
"""

from datetime import datetime


class Tournament:
    def __init__(self, items):
        """items: list of epoch indices to rank."""
        self.items = list(items)
        self.n = len(self.items)
        # Choice history for logging
        self.history = []
        # sorted sublists that get merged pairwise
        self.sublists = [[x] for x in self.items]
        self.top_k = min(3, self.n)
        self.comparison_count = 0
        self.results = None  # set when done

        # Current merge operation
        self._left = []
        self._right = []
        self._merged = []
        self._li = 0
        self._ri = 0

        # Merge state
        self._merge_queue = []  # pairs of sublists to merge
        self._new_sublists = []
        self._leftover = None
        self._prepare_merge_round()

        # Undo stack: each entry stores the full state before a choice
        self._undo_stack = []

        # Advance to first comparison
        self._advance_to_next_comparison()

    @staticmethod
    def _merge_cost(a, b):
        """Expected comparisons to fully merge sorted lists of sizes a and b."""
        if a == 0 or b == 0:
            return 0.0
        return a + b - a / (b + 1) - b / (a + 1)

    def _expected_remaining(self):
        """Expected comparisons left, from the current merge state.

        A round with a single merge stops after top_k picks (see
        _advance_to_next_comparison); every other merge runs in full.
        """
        if self.results is not None:
            return 0.0
        k = self.top_k
        cost = self._merge_cost(len(self._left) - self._li, len(self._right) - self._ri)
        if not self._merge_queue and not self._new_sublists:
            cost = min(cost, k - len(self._merged))

        # Sublist sizes the next round starts from, in merge order
        sizes = [len(s) for s in self._new_sublists] + [len(self._left) + len(self._right)]
        for left, right in self._merge_queue:
            cost += self._merge_cost(len(left), len(right))
            sizes.append(len(left) + len(right))
        if self._leftover:
            sizes.append(len(self._leftover))

        while len(sizes) > 1:
            pairs = list(zip(sizes[0::2], sizes[1::2]))
            if len(pairs) == 1:
                cost += min(k, self._merge_cost(*pairs[0]))
            else:
                cost += sum(self._merge_cost(a, b) for a, b in pairs)
            sizes = [a + b for a, b in pairs] + ([sizes[-1]] if len(sizes) % 2 else [])
        return cost

    def _prepare_merge_round(self):
        """Pair up sublists for a merge round."""
        self._merge_queue = []
        i = 0
        while i + 1 < len(self.sublists):
            self._merge_queue.append((self.sublists[i], self.sublists[i + 1]))
            i += 2
        # odd one out stays as-is
        self._leftover = self.sublists[i] if i < len(self.sublists) else None
        self._new_sublists = []

        if self._merge_queue:
            self._start_next_merge()

    def _start_next_merge(self):
        """Start merging the next pair from the queue."""
        if not self._merge_queue:
            return False
        left, right = self._merge_queue.pop(0)
        self._left = left
        self._right = right
        self._merged = []
        self._li = 0
        self._ri = 0
        return True

    def _advance_to_next_comparison(self):
        """Advance state until we need user input or are done."""
        while True:
            # Check if current merge is done or can be short-circuited
            if self._li >= len(self._left):
                self._merged.extend(self._right[self._ri:])
                self._finish_current_merge()
                if not self._try_next():
                    return
                continue
            if self._ri >= len(self._right):
                self._merged.extend(self._left[self._li:])
                self._finish_current_merge()
                if not self._try_next():
                    return
                continue

            # We already have enough top elements in this merge
            if len(self._merged) >= self.top_k and len(self._merge_queue) == 0 and len(self._new_sublists) == 0:
                # Only short-circuit on the very last merge
                remaining = (self._left[self._li:] + self._right[self._ri:])
                self._merged.extend(remaining)
                self._finish_current_merge()
                if not self._try_next():
                    return
                continue

            # Need user comparison
            return

    def _finish_current_merge(self):
        """Mark current merge as complete."""
        self._new_sublists.append(self._merged)

    def _try_next(self):
        """Try to start the next merge or round. Returns True if more work, False if done."""
        if self._merge_queue:
            self._start_next_merge()
            return True

        # Round complete
        if self._leftover:
            self._new_sublists.append(self._leftover)
            self._leftover = None

        self.sublists = self._new_sublists
        self._new_sublists = []

        if len(self.sublists) <= 1:
            # Done
            self.results = self.sublists[0] if self.sublists else []
            return False

        self._prepare_merge_round()
        return True

    def is_done(self):
        return self.results is not None

    def current_pair(self):
        """Return the two items to compare, or None if done."""
        if self.is_done():
            return None
        if self._li < len(self._left) and self._ri < len(self._right):
            return (self._left[self._li], self._right[self._ri])
        return None

    def get_state(self):
        """Snapshot full state for undo."""
        import copy
        return {
            'sublists': copy.deepcopy(self.sublists),
            'merge_queue': copy.deepcopy(self._merge_queue),
            'leftover': copy.deepcopy(self._leftover) if self._leftover else None,
            'new_sublists': copy.deepcopy(self._new_sublists),
            'left': list(self._left),
            'right': list(self._right),
            'merged': list(self._merged),
            'li': self._li,
            'ri': self._ri,
            'comparison_count': self.comparison_count,
            'results': copy.deepcopy(self.results) if self.results else None,
        }

    def restore_state(self, state):
        """Restore from a snapshot."""
        self.sublists = state['sublists']
        self._merge_queue = state['merge_queue']
        self._leftover = state['leftover']
        self._new_sublists = state['new_sublists']
        self._left = state['left']
        self._right = state['right']
        self._merged = state['merged']
        self._li = state['li']
        self._ri = state['ri']
        self.comparison_count = state['comparison_count']
        self.results = state['results']

    def choose(self, winner):
        """
        winner: 'left' or 'right' — which item wins this comparison.
        Returns the next pair or None if done.
        """
        if self.is_done():
            return None

        # Save state for undo
        self._undo_stack.append(self.get_state())

        # Log the choice
        pair = self.current_pair()
        if pair:
            self.history.append({
                'left': pair[0],
                'right': pair[1],
                'winner': winner,
                'timestamp': datetime.now().isoformat(),
            })

        self.comparison_count += 1

        if winner == 'left':
            self._merged.append(self._left[self._li])
            self._li += 1
        else:
            self._merged.append(self._right[self._ri])
            self._ri += 1

        self._advance_to_next_comparison()
        return self.current_pair()

    def undo(self):
        """Undo last choice. Returns the restored pair or None if nothing to undo."""
        if not self._undo_stack:
            return None
        state = self._undo_stack.pop()
        self.restore_state(state)
        if self.history:
            self.history.pop()
        return self.current_pair()

    def progress(self):
        """Return (current, estimated_total), re-estimated from the live state."""
        if self.is_done():
            return (self.comparison_count, self.comparison_count)
        remaining = max(1, round(self._expected_remaining()))
        return (self.comparison_count, self.comparison_count + remaining)

    def get_top_k(self):
        """Return top-k results once done."""
        if self.results is None:
            return None
        return self.results[:self.top_k]

    def get_history(self):
        """Return full comparison history."""
        return list(self.history)

    def force_finish(self):
        """Force tournament to finish with current best ordering."""
        if self.results is not None:
            return
        # Collect all items from all sources: merged so far, in-progress merge,
        # pending merge queue, completed new sublists, and leftover
        seen = set()
        ordered = []

        def add_items(items):
            for item in items:
                if item not in seen:
                    seen.add(item)
                    ordered.append(item)

        # Current merge progress (partially sorted)
        add_items(self._merged)
        add_items(self._left[self._li:])
        add_items(self._right[self._ri:])

        # Already completed merges this round
        for sl in self._new_sublists:
            add_items(sl)

        # Pending merges in queue
        for left, right in self._merge_queue:
            add_items(left)
            add_items(right)

        # Leftover from odd count
        if self._leftover:
            add_items(self._leftover)

        # Any remaining from previous round sublists not yet queued
        for sl in self.sublists:
            add_items(sl)

        self.results = ordered
