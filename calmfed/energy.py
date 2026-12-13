"""Analytical MCU energy/latency model, Eqs. (16)-(17). All outputs are ESTIMATES with assumed
constants; replace them with measurements on target hardware."""


def inference_cost(n_mac, e_mac_pj=(2, 10), n_mem=None, e_mem_pj=20.0, kappa=0.5, fclk=64e6):
    n_mem = n_mac if n_mem is None else n_mem
    lo = (n_mac * e_mac_pj[0] + n_mem * e_mem_pj * 0.1) * 1e-12
    hi = (n_mac * e_mac_pj[1] + n_mem * e_mem_pj * 0.1) * 1e-12
    return {"E_inf_uJ_low": lo * 1e6, "E_inf_uJ_high": hi * 1e6, "latency_ms": n_mac / (kappa * fclk) * 1e3}


def upload_bits(n_params, bits=8):
    return n_params * bits
