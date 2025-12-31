class PriorityQueue:
    """
    Implements a 4-ary Min-Priority Queue.
    This reduces tree height by half compared to binary heap, 
    making 'push' operations faster, which is beneficial for HNSW.
    """
    def __init__(self):
        self._data = []
        self.d = 4 # The branching factor

    def __len__(self):
        return len(self._data)

    def _sift_up(self, i):
        # Move element up the tree (O(log_4 N))
        while i > 0:
            parent_idx = (i - 1) // self.d
            if self._data[i][0] < self._data[parent_idx][0]:
                self._data[i], self._data[parent_idx] = self._data[parent_idx], self._data[i]
                i = parent_idx
            else:
                break

    def _sift_down(self, i):
        # Move element down the tree
        n = len(self._data)
        while True:
            # Start with the current node as the smallest
            smallest_idx = i
            child_start = self.d * i + 1
            child_end = min(child_start + self.d, n)

            # Check all d children (linear scan of children)
            for child_idx in range(child_start, child_end):
                if self._data[child_idx][0] < self._data[smallest_idx][0]:
                    smallest_idx = child_idx

            if smallest_idx != i:
                self._data[i], self._data[smallest_idx] = self._data[smallest_idx], self._data[i]
                i = smallest_idx
            else:
                break

    def push(self, item):
        """Adds an item. Item must be (priority, value)."""
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def pop(self):
        """Removes and returns item with smallest priority."""
        if not self._data:
            raise IndexError("pop from empty priority queue")
        
        item = self._data[0]
        last_item = self._data.pop()
        
        if self._data:
            self._data[0] = last_item
            self._sift_down(0)
            
        return item
    
    def peek(self):
        if not self._data:
            raise IndexError("peek from empty priority queue")
        return self._data[0]