# Exact Set Cover solver

Python standard-library solver for the make.fun Exact Set Cover Benchmark.
Reads /input/<id>.in and writes /output/<id>.out when run by the grader;
falls back to stdin/stdout locally. Outputs the minimum number of subsets
covering the universe, or -1 when impossible, one answer per line.
