# algorithms/ — algorithm implementation and dataset preprocessing only

| path | content |
|---|---|
| `solver/common.hpp` | RNG, clocks, JSON emission, SHA-256, binary buffers |
| `solver/config.hpp` | flat key/value configuration (JSON reader, `--set`), built-in defaults |
| `solver/instance.hpp` | Cordeau PVRPTW reader, distances, granular neighbour lists |
| `solver/solution.hpp` | solution representation, exact evaluation, solution JSON |
| `solver/search.hpp` | shared tabu-search engine, penalties, perturbation |
| `solver/construct.hpp` | construction policies and diversified seed bank |
| `solver/crossover.hpp` | day / neighbourhood route-block crossovers, reconciliation, solution distance |
| `solver/parallel.hpp` | asynchronous coordinator and worker processes (methods A–D) |
| `solver/main.cpp` | command line `pvsolve {solve,bank,eval,info,env}` |
| `preprocessing/cordeau.py` | Python reader of the instance format + instance statistics |
| `preprocessing/instance_table.py` | builds `configs/shared/a1_instances.json` from `../benchmarks/` (`--check` verifies it) |

Build: `make all` in `algo1_gats/` (unit tests of this code are in `utils/tests/unit_tests.cpp`).
