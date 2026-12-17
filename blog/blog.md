# 2.5x faster shuffles with disk-based shuffles in Ray Data

[You-Cheng Lin](mailto:c-youcheng.lin@anyscale.com) Dec 18, 2026
A few months ago, we introduced [Shuffle V2](https://www.anyscale.com/blog/ray-data-shuffle-v2) to Ray Data, a rewrite of Ray Data’s hash shuffle using map and reduce tasks. Moving intermediate data from actor heaps to the Ray object store made shuffle more resilient to failures.

However, scaling to workloads larger than memory exposed a new limitation: V2 relied on Ray’s general-purpose object spilling when RAM filled up, leaving shuffle with no control over how intermediate files were laid out or read back.

To solve this, we’ve revamped Ray Data’s default shuffle backend to use a **disk-based** implementation. Map tasks now write intermediate data directly to local disk and reducers fetch it over Arrow Flight, an RPC framework built on Apache Arrow for transferring Arrow data without extra serialization. We’ve ported our shuffle-based operators to use the disk-based backend, simplified the physical execution plan, and added optimizer rules to shrink the volume of data moved in the first place.

In our benchmarks, these upgrades make Ray Data over 2.5× faster than Ray 2.58 across all 22 TPC-H SF1000 queries (up to nearly 7× on Q17), with over 2.3× speedups on `sort`, 2× on joins, around 1.7× on aggregations, and nearly 1.5× on `random_shuffle` on the same hardware.

You can try Ray Data’s disk-based shuffle today in Ray 2.62. It's already enabled by default\!

## Why move shuffle out of the object store?

In previous versions of Ray Data shuffle, the dataplane used the Ray object store, making it easy to transfer data across nodes on top of existing infrastructure. However, the Ray object store is designed to be general-purpose and provide simple primitives, and using it for shuffle intermediates introduced three costs:

* **Limited control over disk layout.** Ray’s spilling system can batch unrelated objects into the same file, so shuffle cannot rely on it to group objects by destination partition. In addition, because objects are immutable, map tasks cannot append to existing ones and must create new objects instead, which leads to a small-object problem.
* **Pressure on object-store memory.** Intermediate objects occupy space that active tasks also need for their inputs and outputs. Once that space fills, shuffle depends on spilling to make progress, and this makes shuffle slow. Since intermediate data isn't read until the reduce phase begins, there is no reason to hold it in the object store.
* **Metadata that grows with the number of intermediate objects.** With one object reference per intermediate object, the driver tracks roughly `map tasks × partitions` references. At large scales, managing those references slows scheduling and can exhaust driver memory.

Writing shuffle data directly to disk lets us choose its layout, append to partition files, and pass reducers a short list of file locations and the byte ranges they need. Shuffle intermediates no longer pass through the object store, leaving more room for task inputs and outputs.

## Enabling disk-based shuffle by default

Disk-based shuffle is enabled by default as of Ray 2.62. It supports joins, groupby and aggregations, keyed repartition, sort, and `random_shuffle`.

The intermediate data lives on each worker’s local disk and reducers retrieve it over Arrow Flight. With this, local disk capacity becomes the main storage for shuffle intermediates.
![][image1]

**Figure 1\.** Data flow and coordination in Ray Data disk shuffle.

Alongside moving shuffle intermediates to local disk, this release includes four related improvements covered below:

* **Sort and random shuffle on disk.** We moved `Dataset.sort()` and `Dataset.random_shuffle()` to the disk-based backend so map tasks can start as soon as input arrives without waiting for full materialization or upfront sampling for sort.
* **Operator fusion and shared partition files.** We removed 1 GiB input batching to fuse upstream map operators into the shuffle map, and we merged per-task outputs into shared node-level partition files.
* **Adaptive aggregations.** Before shuffling, a groupby normally combines rows with the same key on the map side (partial aggregation). When almost every key is unique, this costs time and saves nothing, so Ray Data now samples the input and skips it in that case. More aggregation functions also run on the vectorized engine, which processes whole Arrow columns at once instead of calling Python once per group.
* **Query optimizer rules.** We added four default rules, including projection pushdown through joins and aggregation shuffle elimination, to reduce the volume of data shuffled.

## Sort and random shuffle are now on disk shuffle

In previous versions of Ray Data, sort and `random_shuffle` ran on the object store, which introduced a few limitations:

* **Upfront sampling barrier (sort only).** Partitioning could not start before the sampling stage had finished.
* **Full materialization before starting.** Map tasks had to wait for the entire dataset to be materialized in the object store before they could begin.

When dataset size exceeded object store memory, performance degraded even further than other shuffle operations because an extra sampling stage introduced another phase that spilled intermediate data to disk.

To deal with these problems, sort and `random_shuffle` now use disk shuffle. Moving intermediate data to disk lets map tasks start as input blocks arrive instead of waiting to materialize the full dataset in the object store, while also enabling operations like fetching specific ranges from an intermediate file. This unlocks different shuffle strategies for sort and `random_shuffle` and makes these optimizations possible.

For `sort`, we also changed the execution order. Previously, map tasks had to wait for input sampling to finish before partitioning data. Now, each map task sorts its incoming blocks, writes a sorted file to disk, and collects key samples along the way. Once map tasks finish, the driver picks partition boundaries from those samples, and reducers fetch and merge the matching range from every file.

![][image2]

**Figure 2\.**  Sort in Ray 2.58 and Ray 2.62.

`random_shuffle` needs no boundaries at all. Each map task shuffles its rows and sends them to random partitions on disk, and each reducer shuffles its partition's rows once more before returning them.

## Operator fusion and shared partition files

Moving intermediate data out of the object store also removed constraints elsewhere in the execution plan.

### Fuse upstream work into the shuffle writer

The object-store shuffle batched inputs into 1 GiB blocks before partitioning. Without that step, small input blocks could produce millions of tiny objects.

The disk writer can append data to partition files, so it no longer needs this batching mechanism to control the object count. We removed that and re-implemented the shuffle writer as a regular `MapOperator`.

That allows Ray Data’s existing fusion rules to combine compatible upstream operations with the shuffle writer. Reads, `map_batches`, filters, and projections can run in the same task that partitions rows and writes them to disk. This avoids an additional object-store roundtrip and a separate task boundary.

### Share partition files across map tasks

The first disk implementation wrote separate files for each map task. A reducer still needed one range per map task, and the driver still tracked metadata proportional to `map tasks × partitions`. In a TPC-H SF1000 join, that amounted to roughly 8 million ranges and 260 MB of metadata.

For hash shuffle, map tasks on the same node now append records for a partition to a shared file. Each task adds its rows to the end of the file as records, each written in a single write, and the operating system places each write after the last one, so tasks never overwrite each other's data. A reducer can fetch one partition file per node, reducing the number of fetch locations to `nodes × partitions`.

Records include a per-attempt token. If a task fails after writing some records and is retried, reducers can skip records from the stale attempt.

## Faster aggregations

Before shuffling, Ray Data attempts to combine rows with the same key into partial results, for example, a sum per key to reduce the data sent to reducers. When most rows have different keys, however, this adds hashing work without reducing much data. To prevent overhead, Ray Data samples each map task's input and can skip partial aggregation when the number of distinct keys exceeds 80% of the sampled rows. It sends raw rows instead and reducers combine them with any partial results in a single groupby.

We’ve also extended this adaptive approach to `AbsMax`, `Std`, `AsList`, `Quantile`, `ValueCounter`, and `TopKUnique` by moving them onto the vectorized aggregation engine. For supported input types, these functions now avoid per-group Python calls and can also skip partial aggregation when it would add unnecessary work.

## Shuffle fewer bytes

Ray Data now applies four new optimizations by default:

* **Projection pushdown through joins.** The optimizer tracks which columns downstream operators need and pushes those requirements through joins, aggregations, and sorts toward the reads. This reduces the need to add `select_columns` manually to each input table.
* **Derived join-side predicates.** When an OR condition references both join inputs, the optimizer derives filters that can be applied to each input before the join. These filters reduce the rows shuffled, while the original condition stays after the join to preserve the exact result.
* **Top-N rewrite.** For `sort(...).limit(n)`, Ray Data keeps the top `n` rows from each block before the shuffle, then merges those candidates instead of globally sorting every row.
* **Aggregation shuffle elimination.** When a groupby uses the same key as the preceding join, Ray Data can aggregate within the existing join partitions and avoid another shuffle because the join already put all rows with that key in the same partition.

## Results

We compared Ray 2.62 with Ray 2.58, which we used in our previous Shuffle V2 [announcement blog](https://www.anyscale.com/blog/ray-data-shuffle-v2). For TPC-H, we also ran Spark on a Databricks cluster with the same worker instance types and count. The main benchmarks used eight `m5d.4xlarge` workers each with 16 vCPUs, 64 GiB of RAM, and two 300 GB local NVMe disks plus an `m5d.2xlarge` head node, giving 128 vCPUs and 512 GiB of RAM across the workers. We ran each workload twice and took the faster time. Across the tested workloads, the disk shuffle completed every run without object-store spilling.
![][image3]

**Figure 3\.** TPC-H SF1000 overall wall seconds comparison across Ray 2.62, Ray 2.58, and Spark 4.2.0.

![][image4]

**Figure 4\.** Per-query runtime across Ray 2.62, Ray 2.58, and Spark 4.2.0 for TPC-H SF1000.

Across all 22 queries, Ray 2.62 finished in 1,204 seconds compared to 3,190 seconds on Ray 2.58, a 2.65× overall speedup. Twenty-one queries improved and Q1 stayed flat, with the largest gains (up to 6.75× on Q17) coming from shuffle-heavy queries like Q17, Q18, Q3, and Q9.

Spark 4.2.0 took 2,115 seconds with AQE and broadcast joins disabled (we plan to support both in the next release), making Ray 1.76× faster overall and faster on 18 of the 22 queries.

In terms of geometric mean across all 22 queries, Ray 2.62 averages 48.6 seconds versus 94.5 seconds on Ray 2.58 (1.94×) and 70.9 seconds on Spark 4.2.0 (1.46×).

### Sort and random shuffle![][image5]

**Figure 5\.** Performance comparison for sort and `random_shuffle` on disk versus Ray 2.58 object store across input sizes.

Ray 2.58 spilled to disk at every tested input size, reaching 2.70 TB on the 1 TB sort and 1.81 TB on the 1 TB `random_shuffle`, while disk shuffle triggered zero object-store spilling.

For sort, speedups scaled with dataset size from 1.63× at 100 GB to 2.32× at 1 TB, cutting runtime from 1,110.5 to 479.0 seconds. `random_shuffle` saw consistent 1.44–1.49× speedups across all sizes, dropping the 1 TB run from 541.1 to 369.2 seconds.

### Joins![][image6]

**Figure 6\.** Disk join performance on Ray 2.62 compared to Ray 2.58 across inner, left outer, right outer, and full outer join types.

Across inner, left outer, right outer, and full outer joins, Ray 2.58 took about 600 seconds and spilled roughly 0.6 TB per run through the object store. Ray 2.62 took around 307 seconds, delivering a 2× speedup with no object-store spilling.

### Aggregations

![][image7]**Figure 7\.** Disk shuffle performance compared to Ray 2.58 object store on high-cardinality groupby aggregation.

On the high-cardinality aggregate\_groups workload, disk shuffle was 1.74× faster, cutting runtime from 158 to 90.6 seconds.

The table below summarizes runtimes and speedups across the main workloads covered in our benchmarks.

| Workload (SF1000) | Ray 2.58 (Object Store) | Ray 2.62 (Disk Shuffle) | Speedup vs. Ray 2.58 |
| :---- | :---- | :---- | :---- |
| TPC-H (22 queries total) | 3,190 s | 1,204 s | 2.65× |
| TPC-H (22 queries geometric mean) | 94 s | 49 s | 1.94x |
| Joins (4 join types) | 593–631 s | 306.0–308.1 s | ≈2x |
| Aggregations | 158 s | 90.6 s | 1.74× |
| Sort (1TB) | 1,110.5 s | 479.0 s | 2.32× |
| Random Shuffle (1TB) | 541.1 s | 369.2 s | 1.47× |

## What's Next

Shuffle is not the bottleneck in Ray Data anymore, which frees us up to tackle the next set of limitations around query planning, scheduling, and data skew. On the planning side, we’re continuing to push more intelligence into the logical optimizer so it can eliminate redundant data movement and take over the manual tuning users still rely on today. At the execution layer, we plan to move shuffle onto the actor-only backend, allowing map and reduce stages to use the same resource accounting and scheduling model as the rest of a Ray Data pipeline.

Together, these changes move Ray Data closer to our goal of making large-scale, multi-terabyte pipelines fast and reliable out of the box, without requiring users to become distributed systems experts.

[image1]: ./ray-data-disk-shuffle.png
[image2]: ./sort_before_after.png
[image3]: ./tpch_totals.png
[image4]: ./tpch_per_query.png
[image5]: ./sort_random_shuffle.png
[image6]: ./join_by_type.png
[image7]: ./agg_high_cardinality.png
