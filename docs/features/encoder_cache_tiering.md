# Encoder cache tiering capacity

`ECTieringConnector` promotes filesystem entries into the CPU cache before
loading them onto the device. Each entry occupies complete CPU blocks, including
padding in the final block. The CPU budget (`ec_cpu_bytes`) is rounded down to
a whole number of blocks.

When reusing a filesystem cache directory after reducing the CPU budget, an
entry may exceed the entire CPU cache capacity. Such entries are treated as
cache misses so the encoder can recompute them. Their valid filesystem files
are retained for a later service with sufficient CPU capacity. Recomputed
results that exceed CPU capacity also skip CPU saving and filesystem
write-through. Entries that fit exactly within the CPU capacity remain eligible
for promotion.
