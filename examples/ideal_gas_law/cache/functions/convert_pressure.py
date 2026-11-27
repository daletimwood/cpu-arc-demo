"""Convert a pressure value from kPa to multiple common units including MPa, bar, and atm"""

def semantic_function(ctx):
    """Convert a pressure value from kPa to multiple common units including MPa, bar, and atm."""
    pressure_kpa = load(ctx, "the pressure value in kilopascals (kPa)", d_type=float)
    pressure_mpa = round(pressure_kpa / 1000.0, 4)
    pressure_bar = round(pressure_kpa / 100.0, 2)
    pressure_atm = round(pressure_kpa / 101.325, 2)

    narrate(ctx, f"{pressure_kpa:.2f} kPa / 1000 = {pressure_mpa:.2f} MPa")
    narrate(ctx, f"{pressure_kpa:.2f} kPa / 100 = {pressure_bar:.2f} bar")
    narrate(ctx, f"{pressure_kpa:.2f} kPa / 101.325 = {pressure_atm:.2f} atm")

    return {
        "the pressure in kPa": round(pressure_kpa, 2),
        "the pressure in MPa": round(pressure_mpa, 2),
        "the pressure in bar": pressure_bar,
        "the pressure in atm": pressure_atm,
    }
