# strict: "3" and true are not numbers. allow_inf_nan: NaN and Infinity are rejected.
# extra forbid: a typo like "windw" is an error, not silently ignored (which would run with the default window).
STRICT = {"strict": True, "allow_inf_nan": False, "extra": "forbid"}
