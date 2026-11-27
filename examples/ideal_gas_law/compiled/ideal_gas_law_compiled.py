"""Standalone compiled CPU-ARC module for scibench_ideal_gas_001 (ideal_gas_law_pressure).

Generated statically by ARCCompiler (Section 2.2.3).
Zero embedding engine and zero vector store required at execution time.
Remaining lm() / extract() calls invoke the configured target model T.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Any


class CompiledContext:
    """Minimal standalone context holding target model T and narration trace."""

    def __init__(self, target_model: Any | None = None) -> None:
        self.target_model = target_model or _DefaultOfflineTargetModel()
        self.narration_trace: list[str] = []


class _DefaultOfflineTargetModel:
    """Deterministic fallback target model T when no external API model is provided."""

    def complete(self, prompt: str) -> str:
        low = prompt.lower()
        if "temperature unit" in low and "reply with exactly one of: c, k" in low:
            m = re.search(r"'([^']+)'", prompt)
            sample = m.group(1) if m else prompt
            if re.search(r"(?:°\s*c|\bcelsius\b|\bc\b)", sample, flags=re.IGNORECASE):
                return "C"
            return "K"
        quoted = re.findall(r"text:\s*(.+)", prompt, flags=re.IGNORECASE)
        src = quoted[-1] if quoted else prompt
        m_num = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", src)
        return m_num.group(0) if m_num else src.strip()


def narrate(ctx: CompiledContext, message: str) -> None:
    ctx.narration_trace.append(message)


def lm(ctx: CompiledContext, prompt: str) -> str:
    return ctx.target_model.complete(prompt)


def convert(ctx: CompiledContext, value: Any, d_type: type) -> Any:
    if d_type is Any or value is None:
        return value
    if isinstance(value, d_type) and not (d_type is int and isinstance(value, bool)):
        return value
    if d_type is str:
        return str(value)
    if d_type is bool:
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return bool(value)
    if d_type is float:
        try:
            return float(value)
        except ValueError:
            m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
            if m:
                return float(m.group(0))
            raise
    if d_type is int:
        try:
            return int(value)
        except ValueError:
            m = re.search(r"[-+]?\d+", str(value))
            if m:
                return int(m.group(0))
            raise
    if isinstance(value, str):
        return d_type(ast.literal_eval(value.strip()))
    return d_type(value)


def extract(ctx: CompiledContext, text: str, prompt: str, d_type: type | None = None) -> Any:
    full_prompt = f"Extract only {prompt} from the text below.\nText: {text}"
    raw = ctx.target_model.complete(full_prompt).strip() or text
    return convert(ctx, raw, d_type) if d_type is not None else raw


def convert_temperature(ctx, the_temperature_value_with: str) -> dict:
    """Convert a temperature value from Celsius or Kelvin to Kelvin."""
    temp_with_unit = convert(ctx, the_temperature_value_with, str)
    narrate(ctx, f'Received temperature specification: {temp_with_unit}')
    temp_value = extract(ctx, temp_with_unit, 'the numeric temperature value', d_type=float)
    narrate(ctx, f'Extracted numeric temperature value: {temp_value}')
    temp_unit = lm(ctx, f"What is the temperature unit in '{temp_with_unit}'? Reply with exactly one of: C, K")
    temp_unit = temp_unit.strip().upper()
    narrate(ctx, f'Detected temperature unit: {temp_unit}')
    if 'C' in temp_unit:
        temp_kelvin = temp_value + 273.0
        narrate(ctx, f'{temp_value} C + 273 = {temp_kelvin} K')
    else:
        temp_kelvin = temp_value
        narrate(ctx, f'Already in Kelvin: {temp_kelvin} K')
    return {'the temperature in Kelvin': temp_kelvin}


def convert_pressure(ctx, the_pressure_value_in: float) -> dict:
    """Convert a pressure value from kPa to multiple common units including MPa, bar, and atm."""
    pressure_kpa = convert(ctx, the_pressure_value_in, float)
    pressure_mpa = round(pressure_kpa / 1000.0, 4)
    pressure_bar = round(pressure_kpa / 100.0, 2)
    pressure_atm = round(pressure_kpa / 101.325, 2)
    narrate(ctx, f'{pressure_kpa:.2f} kPa / 1000 = {pressure_mpa:.2f} MPa')
    narrate(ctx, f'{pressure_kpa:.2f} kPa / 100 = {pressure_bar:.2f} bar')
    narrate(ctx, f'{pressure_kpa:.2f} kPa / 101.325 = {pressure_atm:.2f} atm')
    return {'the pressure in kPa': round(pressure_kpa, 2), 'the pressure in MPa': round(pressure_mpa, 2), 'the pressure in bar': pressure_bar, 'the pressure in atm': pressure_atm}


def compute_ideal_gas_pressure(ctx, molar_amount: str, volume: str, temperature: str, gas_name: str, gas_model: str) -> dict:
    """Calculate the pressure exerted by a gas using PV = nRT, rearranged to P = nRT/V."""
    molar_amount_str = convert(ctx, molar_amount, str)
    volume_str = convert(ctx, volume, str)
    temperature_str = convert(ctx, temperature, str)
    gas_name = convert(ctx, gas_name, str)
    gas_model = convert(ctx, gas_model, str)
    narrate(ctx, f'Calculating pressure for {gas_name} using the {gas_model} law')
    narrate(ctx, f'Given: n = {molar_amount_str}, V = {volume_str}, T = {temperature_str}')
    n = extract(ctx, molar_amount_str, 'the numeric molar amount', d_type=float)
    narrate(ctx, f'Extracted amount of substance: n = {n} mol')
    volume_value = extract(ctx, volume_str, 'the numeric volume value', d_type=float)
    narrate(ctx, f'Extracted volume: V = {volume_value} dm^3')
    narrate(ctx, 'Converting temperature...')
    temp_result = convert_temperature(ctx, the_temperature_value_with=temperature_str)
    T = convert(ctx, temp_result['the temperature in Kelvin'], float)
    narrate(ctx, f'Temperature in Kelvin: T = {T} K')
    R = 8.314
    narrate(ctx, f'Using R = {R} kPa*dm^3*mol^-1*K^-1')
    narrate(ctx, f'P = nRT/V = {n} * {R} * {T} / {volume_value}')
    pressure_kpa = round(n * R * T / volume_value, 2)
    narrate(ctx, f'P = {pressure_kpa:.2f} kPa')
    narrate(ctx, 'Converting pressure to other units...')
    pressure_result = convert_pressure(ctx, the_pressure_value_in=pressure_kpa)
    pressure_mpa = convert(ctx, pressure_result['the pressure in MPa'], float)
    pressure_bar = convert(ctx, pressure_result['the pressure in bar'], float)
    pressure_atm = convert(ctx, pressure_result['the pressure in atm'], float)
    summary = f'The pressure exerted by {n} mol of {gas_name} in {volume_value} dm^3 at {T} K is {pressure_mpa:.2f} MPa ({pressure_kpa:.2f} kPa)'
    narrate(ctx, f'Final: {pressure_kpa:.2f} kPa = {pressure_mpa:.2f} MPa = {pressure_bar:.2f} bar = {pressure_atm:.2f} atm')
    return {'the calculated pressure in kPa': pressure_kpa, 'the calculated pressure in MPa': pressure_mpa, 'the calculated pressure in bar': pressure_bar, 'the calculated pressure in atm': pressure_atm, 'summary of the calculation': summary}

def run(molar_amount: Any, volume: Any, temperature: Any, gas_name: Any, gas_model: Any, target_model: Any | None = None) -> dict[str, Any]:
    """Execute the compiled reasoning network and return outputs + narration trace."""
    ctx = CompiledContext(target_model=target_model)
    outputs = compute_ideal_gas_pressure(ctx, molar_amount=molar_amount, volume=volume, temperature=temperature, gas_name=gas_name, gas_model=gas_model)
    return {"outputs": outputs, "narration": list(ctx.narration_trace)}
