import random
import math
import pickle
import sys
import os
# Assumes priority_queue.py exists in the same folder
from priority_queue import PriorityQueue

class Node:
    def __init__(self, id, vector, level):
        self.id = id
        self.vector = vector
        self.level = level
        self.neighbors = [[] for _ in range(level + 1)]

class HNSW:
    def __init__(self, m=16, ef_construction=128):
        self.m = m
        self.ef_construction = ef_construction
        self.m0 = m * 2
        self.level_mult = 1 / math.log(m)
        self.nodes = {} 
        self.entry_point = None
        self.max_level = -1
        self.deleted_ids = set()
        self.rng = random.Random(42)

    def _dist(self, v1, v2):
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    def _get_random_level(self):
        r = self.rng.random()
        return int(-math.log(r) * self.level_mult)

    def _search_layer(self, query, entry_node, level, ef):
        visited = {entry_node.id}
        candidates = PriorityQueue()
        candidates.push((self._dist(query, entry_node.vector), entry_node.id))
        
        w = PriorityQueue()
        w.push((-self._dist(query, entry_node.vector), entry_node.id))

        while len(candidates) > 0:
            curr_dist, curr_id = candidates.pop()
            if not w._data: break
            furthest_res_dist = -w.peek()[0]

            if curr_dist > furthest_res_dist:
                break

            curr_node = self.nodes[curr_id]
            for neighbor_id in curr_node.neighbors[level]:
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    neighbor_node = self.nodes[neighbor_id]
                    dist = self._dist(query, neighbor_node.vector)

                    if dist < furthest_res_dist or len(w) < ef:
                        candidates.push((dist, neighbor_id))
                        w.push((-dist, neighbor_id))
                        if len(w) > ef:
                            w.pop()
                            if w._data:
                                furthest_res_dist = -w.peek()[0]
        
        results_list = [(-d, nid) for d, nid in w._data]
        results_list.sort(key=lambda x: x[0])
        return results_list

    def insert(self, vector, node_id):
        # If inserting an ID that was previously deleted, revive it
        if node_id in self.deleted_ids:
            self.deleted_ids.remove(node_id)
            # In a full system, you might need to update the vector data here.
            # For this demo, we assume the vector is the same or we are just reviving the ID.
            # But strictly speaking, we proceed to standard insert logic below to ensure links are fresh.
        
        # If node exists and is active, we skip (or you could update)
        if node_id in self.nodes and node_id not in self.deleted_ids:
            return 

        level = self._get_random_level()
        new_node = Node(node_id, vector, level)
        self.nodes[node_id] = new_node

        if self.entry_point is None:
            self.entry_point = new_node
            self.max_level = level
            return

        curr_node = self.entry_point
        for l in range(self.max_level, level, -1):
            res = self._search_layer(vector, curr_node, l, 1)
            curr_node = self.nodes[res[0][1]]

        for l in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vector, curr_node, l, self.ef_construction)
            neighbors = [nid for _, nid in candidates[:self.m]]
            new_node.neighbors[l] = neighbors
            for neighbor_id in neighbors:
                neighbor = self.nodes[neighbor_id]
                neighbor.neighbors[l].append(node_id)
                max_m = self.m0 if l == 0 else self.m
                if len(neighbor.neighbors[l]) > max_m:
                    nb_dists = [(self._dist(neighbor.vector, self.nodes[n].vector), n) for n in neighbor.neighbors[l]]
                    nb_dists.sort()
                    neighbor.neighbors[l] = [n for _, n in nb_dists[:max_m]]
            curr_node = self.nodes[candidates[0][1]]

        if level > self.max_level:
            self.max_level = level
            self.entry_point = new_node

    def rebuild(self):
        """
        Garbage Collection:
        1. Extract all non-deleted vectors.
        2. Clear the graph.
        3. Re-insert them.
        """
        print("\n[MAINTENANCE] Threshold exceeded. Rebuilding index...")
        
        # 1. Snapshot active data
        active_vectors = []
        for nid, node in self.nodes.items():
            if nid not in self.deleted_ids:
                active_vectors.append((nid, node.vector))
        
        old_count = len(self.nodes)
        new_count = len(active_vectors)
        print(f" -> Compressing: {old_count} nodes -> {new_count} nodes")

        # 2. Hard Reset
        self.nodes = {}
        self.entry_point = None
        self.max_level = -1
        self.deleted_ids = set()

        # 3. Re-insert
        # (Optional: Shuffle to ensure random insertion order, good for graph health)
        random.shuffle(active_vectors)
        
        for nid, vec in active_vectors:
            self.insert(vec, nid)
            
        print("[MAINTENANCE] Rebuild complete. Index is clean.")

    def delete(self, node_id):
        if node_id not in self.nodes:
            print(f"[WARN] Node {node_id} not found.")
            return

        if node_id in self.deleted_ids:
            print(f"[WARN] Node {node_id} already deleted.")
            return

        self.deleted_ids.add(node_id)
        
        # --- CHECK THRESHOLD ---
        total = len(self.nodes)
        deleted = len(self.deleted_ids)
        if total > 0:
            ratio = (deleted / total) * 100
            print(f"[DELETE] Node {node_id} removed. Garbage: {ratio:.1f}%")
            
            if ratio > 50.0:
                self.rebuild()
        
    def knn_search(self, query, k=1, ef=50):
        if not self.entry_point: return []
        
        curr_node = self.entry_point
        for l in range(self.max_level, 0, -1):
            res = self._search_layer(query, curr_node, l, 1)
            curr_node = self.nodes[res[0][1]]
        
        res = self._search_layer(query, curr_node, 0, ef)
        
        clean_res = []
        for dist, nid in res:
            if nid not in self.deleted_ids:
                clean_res.append((dist, nid))
                if len(clean_res) == k:
                    break
        return clean_res

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename):
        with open(filename, 'rb') as f:
            return pickle.load(f)

# --- INTERACTIVE CLI ---
if __name__ == "__main__":
    FILENAME = "cli_index.pkl"
    
    if os.path.exists(FILENAME):
        try:
            h = HNSW.load(FILENAME)
            print(f"[INIT] Loaded index with {len(h.nodes)} vectors.")
        except:
            h = HNSW()
            print("[INIT] Corrupt file. Started new index.")
    else:
        h = HNSW()
        print("[INIT] Started new index.")

    while True:
        print("\n" + "="*30)
        print(" HNSW MENU (Auto-Rebuild @ 50%)")
        print("="*30)
        print("1. Insert Vector")
        print("2. Search")
        print("3. DELETE Vector")
        print("4. BULK DELETE (Trigger Rebuild)")
        print("5. Show Statistics")
        print("6. Save & Exit")
        
        choice = input("\nEnter choice: ").strip()

        if choice == '1':
            raw = input("Vector (e.g., '0.1 0.5'): ")
            try:
                vec = [float(x) for x in raw.split()]
                new_id = len(h.nodes)
                while new_id in h.nodes: new_id += 1
                h.insert(vec, new_id)
                print(f"[OK] Inserted ID {new_id}")
            except: print("[ERR] Invalid input")

        elif choice == '2':
            raw = input("Query Vector: ")
            try:
                vec = [float(x) for x in raw.split()]
                k = int(input("K: "))
                res = h.knn_search(vec, k=k)
                for dist, nid in res:
                    print(f"-> ID: {nid} | Dist: {dist:.4f}")
            except: print("[ERR] Invalid input")

        elif choice == '3':
            try:
                nid = int(input("ID to delete: "))
                h.delete(nid)
            except: print("[ERR] Invalid ID")

        elif choice == '4':
            print("\n--- BULK DELETE TEST ---")
            total = len(h.nodes)
            if total < 2:
                print("Not enough data to test bulk delete. Insert at least 2 items.")
                continue
                
            # Delete first 60% of nodes to force trigger
            to_delete_count = int(total * 0.6)
            print(f"Attempting to delete {to_delete_count} nodes to trigger rebuild...")
            
            # Get list of IDs
            all_ids = list(h.nodes.keys())
            for i in range(to_delete_count):
                nid = all_ids[i]
                # Check if already deleted
                if nid not in h.deleted_ids:
                    h.delete(nid)
                    # Small pause to let user see the print output
                    if i % 10 == 0: pass 

        elif choice == '5':
            total = len(h.nodes)
            deleted = len(h.deleted_ids)
            active = total - deleted
            ratio = (deleted/total * 100) if total > 0 else 0
            print(f"Total Graph Size: {total}")
            print(f"Deleted (Ghosts): {deleted}")
            print(f"Active Nodes:     {active}")
            print(f"Garbage Ratio:    {ratio:.1f}% (Threshold: 50%)")

        elif choice == '6':
            h.save(FILENAME)
            print("Saved.")
            break