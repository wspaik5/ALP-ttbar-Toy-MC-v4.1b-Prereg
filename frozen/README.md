# frozen/

Simulation modules unchanged since v3.0. They are verified by MD5 at start-up by the runners; any change stops the run.

- endcap_sim.py
- mtag_v22.py
- mtag_v24.py

v4.1b does not edit these files. fitterm_v41.py replaces endcap_sim.compute_dchi2_endcap at run time only (variants L0 and L1), and L0 is checked to be bit-identical to the frozen function.
