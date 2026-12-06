# Course Syllabus & Systems Reference Notes

## Project Evaluation Rubric
Final-year project evaluations compare five controlled system configurations (`S1` through `S5`) on identical test cases. The passing threshold for formatting compliance is measured using automated rule-based checks.

## Database Concurrency & ACID
In relational databases, ACID stands for Atomicity, Consistency, Isolation, and Durability. PostgreSQL implements Multi-Version Concurrency Control (MVCC) and row-level locking (`SELECT ... FOR UPDATE`) to serialize conflicting updates safely.

## Distributed Consensus (Raft)
Raft decomposes consensus into three subproblems: leader election, log replication, and safety. A Raft cluster requires a strict majority quorum (`floor(N / 2) + 1` nodes) to commit log entries.

## CAP Theorem
Brewer's CAP theorem states that a distributed data store can guarantee at most two of Consistency, Availability, and Partition tolerance simultaneously during a network partition.
