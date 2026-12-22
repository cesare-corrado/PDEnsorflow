#!/usr/bin/env python
"""
    Windkessel: each cavity between an atrium at a given pressure and a three-element
    Windkessel, through two valves.

    N. Westerhof, J.W. Lankhaar, B.E. Westerhof, "The arterial Windkessel", Med. Biol. Eng.
    Comput. 47 (2009).
    P. Moireau, "Assimilation de donnees par filtrage pour les systemes hyperboliques du
    second ordre. Applications a la mecanique cardiaque", PhD thesis, Ecole Polytechnique
    (2008), for the valves that open and close and the step done again with the right
    state.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
from gpuSolve.physics.circulation.abstract_circulation import AbstractCirculation


class Windkessel(AbstractCirculation):
    """
    class Windkessel
    For each cavity, of pressure p:
      * the inflow valve: q_in = (p_atrium(t) - p) / inflow_resistance when it is open, 0
        when it is closed;
      * the outflow valve and the Windkessel: q_out = (p - p_c) / impedance when it is open,
        0 when it is closed, and
            compliance dp_c/dt = q_out - (p_c - venous_pressure) / resistance.
    The cavity loses q_out - q_in. The valves are ideal diodes: a valve is open while its
    flow is positive and opens when the pressure behind it is the higher. A step is done
    with given states; check changes them if they disagree with the result, and the step
    is solved again. With both valves closed the volume of the cavity does not change and
    its pressure is the one that keeps it so.
    The trapezoidal rule integrates p_c and the flows: second order between the times
    when a valve opens or closes. The step in which a valve closes takes half the flow of
    the step before, as if the valve had closed in its middle: the solid and the model
    see the same flow, so that no volume is lost.

    config: {'cavities': [dict, ...]}, one dict per cavity with
        inflow_resistance, atrial_pressure (a number, or a function of the time),
        impedance, resistance, compliance, venous_pressure (default 0),
        arterial_pressure (p_c at the beginning).
    Units of the solid: with mm, ms and kPa the resistances are in kPa ms/mm^3 and the
    compliance in mm^3/kPa.
    """

    def __init__(self, config: dict = None):
        self._cavities : list   = []
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        if len(self._cavities) == 0:
            raise ValueError('Windkessel: no cavity; config needs cavities')
        k = len(self._cavities)
        for name in ('inflow_resistance', 'impedance', 'resistance', 'compliance'):
            values = [float(cavity[name]) for cavity in self._cavities]
            if min(values) <= 0.0:
                raise ValueError('Windkessel: {} must be positive'.format(name))
            setattr(self, '_' + name, np.array(values))
        self._venous : np.ndarray   = np.array([float(cavity.get('venous_pressure', 0.0)) for cavity in self._cavities])
        self._atrial : list         = [cavity['atrial_pressure'] for cavity in self._cavities]
        # the state at the beginning of the step: p_c, the flows in and out, the valves
        self._pc : np.ndarray       = np.array([float(cavity['arterial_pressure']) for cavity in self._cavities])
        self._q_in : np.ndarray     = np.zeros(k)
        self._q_out : np.ndarray    = np.zeros(k)
        self._open_in : np.ndarray  = np.zeros(k, dtype=bool)
        self._open_out : np.ndarray = np.zeros(k, dtype=bool)
        self._time : float          = 0.0
        self._dt : float            = None
        self._history : list        = []

    def ncavities(self) -> int:
        return(len(self._cavities))

    def atrial_pressure(self, time: float) -> np.ndarray:
        """ atrial_pressure(time) returns the pressure of each atrium """
        return(np.array([float(p(time)) if callable(p) else float(p) for p in self._atrial]))

    def begin_step(self, time: float, dt: float):
        self._time, self._dt = time, dt

    def _end(self, pressures: np.ndarray, open_in: np.ndarray, open_out: np.ndarray) -> tuple:
        """ q_in, q_out, p_c at the end of the step and the derivatives of the flows """
        p, dt  = np.asarray(pressures, dtype=np.float64), self._dt
        q_in   = np.where(open_in, (self.atrial_pressure(self._time + dt) - p) / self._inflow_resistance, 0.0)
        dq_in  = np.where(open_in, -1.0 / self._inflow_resistance, 0.0)
        # C (pc1 - pc0)/dt = (q0 + q1)/2 - (pc0 + pc1)/(2R) + pv/R, q1 = (p - pc1)/Z if open
        C, R, Z = self._compliance, self._resistance, self._impedance
        known  = C * self._pc / dt + 0.5 * self._q_out - 0.5 * self._pc / R + self._venous / R
        den    = C / dt + 0.5 / R + np.where(open_out, 0.5 / Z, 0.0)
        pc     = (known + np.where(open_out, 0.5 * p / Z, 0.0)) / den
        q_out  = np.where(open_out, (p - pc) / Z, 0.0)
        dq_out = np.where(open_out, (1.0 - 0.5 / (Z * den)) / Z, 0.0)
        return(q_in, q_out, pc, dq_in, dq_out)

    def flow(self, pressures: np.ndarray) -> tuple:
        q_in, q_out, _, dq_in, dq_out = self._end(pressures, self._open_in, self._open_out)
        mean = 0.5 * (self._q_out - self._q_in + q_out - q_in)
        return(mean, np.diag(0.5 * (dq_out - dq_in)))

    def check(self, pressures: np.ndarray) -> bool:
        p                       = np.asarray(pressures, dtype=np.float64)
        q_in, q_out, pc, _, _   = self._end(p, self._open_in, self._open_out)
        # the pressure behind a closed outflow valve is that of the Windkessel left alone
        _, _, pc_closed, _, _   = self._end(p, self._open_in, np.zeros_like(self._open_out))
        open_in  = np.where(self._open_in, q_in >= 0.0, self.atrial_pressure(self._time + self._dt) > p)
        open_out = np.where(self._open_out, q_out >= 0.0, p > pc_closed)
        agree    = bool(np.all(open_in == self._open_in) and np.all(open_out == self._open_out))
        self._open_in, self._open_out = open_in, open_out
        return(agree)

    def finish_step(self, pressures: np.ndarray):
        q_in, q_out, pc, _, _ = self._end(pressures, self._open_in, self._open_out)
        self._q_in, self._q_out, self._pc = q_in, q_out, pc
        self._time += self._dt
        self._history.append(np.concatenate([[self._time], np.asarray(pressures, dtype=np.float64), pc, q_in, q_out,
                                             self._open_in, self._open_out]))

    def state(self) -> tuple:
        return((self._pc.copy(), self._q_in.copy(), self._q_out.copy(), self._open_in.copy(), self._open_out.copy(),
                self._time, len(self._history)))

    def set_state(self, state: tuple):
        self._pc, self._q_in, self._q_out, self._open_in, self._open_out, self._time, count = [
            value.copy() if isinstance(value, np.ndarray) else value for value in state]
        del self._history[count:]

    def arterial_pressure(self) -> np.ndarray:
        """ arterial_pressure() returns p_c of each cavity """
        return(self._pc)

    def valves(self) -> tuple:
        """ valves() returns the state of the inflow and of the outflow valves, True when open """
        return(self._open_in, self._open_out)

    def history(self) -> dict:
        k    = self.ncavities()
        data = np.array(self._history).reshape(-1, 1 + 6 * k)
        return({'time': data[:, 0], 'pressure': data[:, 1:1 + k], 'arterial_pressure': data[:, 1 + k:1 + 2 * k],
                'inflow': data[:, 1 + 2 * k:1 + 3 * k], 'outflow': data[:, 1 + 3 * k:1 + 4 * k],
                'inflow_open': data[:, 1 + 4 * k:1 + 5 * k] > 0.5, 'outflow_open': data[:, 1 + 5 * k:] > 0.5})
