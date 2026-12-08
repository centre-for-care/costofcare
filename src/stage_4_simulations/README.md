# Donor-pool and placebo simulations

The donor-pool benchmark measures pre-care fit and effective donor counts across 19 pool sizes using UKHLS data and ten simulated random-walk populations. It writes profiles under `data/profiles/` in the working directory. [Empirical benchmark](profile_donor_pool.py) · [Random-walk benchmark](simulate_donor_pools.py) · [Weight solver](benchmark_weights.py)

The placebo simulation assigns observed care schedules to never-carers and fits 500 simulated income trajectories. Its respondent assignments and event-time gaps go under `data/draws/`. [Placebo income model](simulate_income_placebos.py)
