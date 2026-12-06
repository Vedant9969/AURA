# Algorithms Reference Notes

## Dijkstra Shortest-Path Priority Queue Invariant
Dijkstra's shortest-path algorithm computes minimum path weights from a single source in a directed or undirected graph with strictly non-negative edge weights (`w >= 0`). Using a binary min-heap priority queue, extracting the minimum tentative vertex and relaxing all outgoing edges runs in O((V + E) log V) time. Negative edge weights violate the greedy settled-vertex invariant.

## Dynamic Programming Memoization vs Tabulation
Dynamic programming applies when a problem exhibits overlapping subproblems and optimal substructure. Top-down memoization caches recursive function calls in a hash table or array on demand, whereas bottom-up tabulation fills a multi-dimensional DP table iteratively along a topological ordering of states to eliminate recursion stack overhead.

## Disjoint-Set Union (Union-Find)
A Disjoint-Set Union structure tracks non-overlapping set partitions via two operations: find (returning the canonical root representative) and union (merging two components). Combining path compression during find with union by rank yields an amortized time complexity of O(alpha(N)) per operation, where alpha is the slowly growing inverse Ackermann function.

## Merge Sort Stability and External Merging
Merge sort partitions an array into halves recursively, sorts each half, and merges two sorted runs in linear O(N) work, guaranteeing O(N log N) worst-case time and preserving relative order of equal keys (stability). When datasets exceed RAM capacity, external merge sort produces sorted disk runs and performs a k-way priority-queue merge across tape or SSD buffers.

## Bellman-Ford Negative-Cycle Detection
The Bellman-Ford single-source shortest-path algorithm supports negative edge weights by executing V - 1 full relaxation passes over all E edges, running in O(V * E) time. Performing a V-th verification pass detects negative-weight cycles: if any edge distance strictly decreases on pass V, the graph contains a reachable negative cycle.

## Trie Prefix Compression (Radix Tree)
A Trie (prefix tree) indexes string keys character by character so shared prefixes occupy common ancestor nodes, supporting lookup and prefix matching in O(L) time for key length L. Radix trees (Patricia tries) compress single-child chains into labeled multi-character edges to reduce pointer memory overhead.
