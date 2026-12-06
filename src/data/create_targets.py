def create_rul_target(df, rul_cap=125, failure_horizon=20):
    """
    Create regression and classification targets
    for complete run-to-failure engine trajectories.
    """

    df = df.copy()

    max_cycles = df.groupby("engine_id")["cycle"].transform("max")

    # Original Remaining Useful Life
    df["RUL"] = max_cycles - df["cycle"]

    # Capped Remaining Useful Life
    df["RUL_capped"] = df["RUL"].clip(upper=rul_cap)

    # Binary failure classification
    df["failure_within_20"] = (
        df["RUL"] <= failure_horizon
    ).astype(int)

    return df