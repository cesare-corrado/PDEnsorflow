#!/usr/bin/env python
"""
    CircAdapt: the closed circulation of the CircAdapt model, version 2015, with the
    cavities of a solid in place of some of its four chambers.

    T. Arts, T. Delhaas, P. Bovendeerd, X. Verbeek, F.W. Prinzen, "Adaptation to mechanical
    load determines shape and properties of heart and blood vessels: a model study", Am. J.
    Physiol. Heart Circ. Physiol. 288 (2005), for the model.
    J. Walmsley, T. Arts, N. Derval et al., "Fast simulation of mechanical heterogeneity in
    the electrically asynchronous heart using the MultiPatch module", PLoS Comput. Biol. 11
    (2015) e1004284, for the version 2015.
    C.M. Augustin, M.A.F. Gsell, E. Karabelas et al., "A computationally efficient
    physiologically comprehensive 3D-0D closed-loop model of the heart and circulation",
    Comput. Methods Appl. Mech. Engrg. 386 (2021) 114092, Appendix A, for the equations
    used here (their numbers are given in the comments) and the coupling to a solid.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
from gpuSolve.physics.circulation.abstract_circulation import AbstractCirculation

CHAMBERS     = ('LV', 'RV', 'LA', 'RA')
COMPARTMENTS = CHAMBERS + ('AO', 'AP', 'VC', 'VP')
VALVES       = ('AV', 'PV', 'MV', 'TV', 'SO', 'PO')
# each valve goes from a compartment to the next one, in the order of COMPARTMENTS
UPSTREAM     = np.array([0, 1, 2, 3, 6, 7])
DOWNSTREAM   = np.array([4, 5, 0, 1, 3, 2])
MMHG         = 133.322368

# SI units: m, m^2, m^3, Pa, s. Per chamber in the order of CHAMBERS, per tube AO AP VC VP,
# per valve in the order of VALVES, per periphery systemic and pulmonary. The values are the
# defaults of the reference simulator's circulation tool, for a cycle of 0.85 s; where that
# tool gives none (the shortening velocity and the time of activation of the atria) they
# were measured on its output, and agree with Table 5 of Augustin et al. for the velocity.
DEFAULTS = {
    'cycle_length':       0.85,
    'blood_density':      1050.0,
    'activation_delay':   [0.16, 0.16, 0.0284, 0.0],
    'activation_time':    [0.425, 0.425, 0.15, 0.15],
    'rise_time_ratio':    [0.25, 0.25, 0.4, 0.4],
    'decay_time_ratio':   [0.25, 0.25, 0.4, 0.4],
    'wall_volume':        [100.0e-6, 50.0e-6, 12.0e-6, 7.0e-6],
    'reference_area':     [10000.0e-6, 12000.0e-6, 6000.0e-6, 6000.0e-6],
    'active_stress':      [120.0e3, 120.0e3, 84.0e3, 84.0e3],
    'passive_stress':     [22.0e3, 22.0e3, 50.0e3, 50.0e3],
    'shortening_velocity': [7.0, 7.0, 14.0, 14.0],
    'chamber_volume':     [108.375e-6, 78.03e-6, 54.1875e-6, 44.43375e-6],
    'tube_pressure':      [90.007389 * MMHG, 13.501108 * MMHG, 0.900074 * MMHG, 3.750308 * MMHG],
    'tube_length':        [0.4, 0.2, 0.4, 0.2],
    'tube_wall_area':     [115.0e-6, 90.0e-6, 45.0e-6, 55.0e-6],
    'tube_area':          [500.0e-6, 500.0e-6, 500.0e-6, 500.0e-6],
    'tube_exponent':      [8.0, 8.0, 10.0, 10.0],
    'valve_area':         [500.0e-6, 500.0e-6, 750.0e-6, 750.0e-6, 500.0e-6, 500.0e-6],
    # the area left to a backward flow. The four valves of the heart close (0); the
    # venous orifices SO and PO are not valves: the reference's tool gives them an area
    # and no leak, and its output has backward flow through them (to -212 mL/s at PO,
    # when the atrium contracts), so their whole area is open both ways (without a
    # valve_leak_area the last two follow valve_area)
    'valve_leak_area':    [0.0, 0.0, 0.0, 0.0, 500.0e-6, 500.0e-6],
    # the length of each valve in its inertance. One length for all, the square root of
    # 500 mm^2: against the reference's tool (30 beats, the last one compared) the largest
    # error of the flow through the tricuspid valve is 7.5 mL/s with it, 38.9 mL/s with
    # the square root of the area of each valve (27.4 mm for the tricuspid and the mitral
    # valve), and the largest error of a chamber volume 1.04 mL against 1.70 mL. Which
    # area of the tool sets it cannot be told from its defaults: those of the tubes and
    # of four of the valves are all 500 mm^2
    'valve_length':       [float(np.sqrt(500.0e-6))] * 6,
    'reference_flow':     85.0e-6,
    'pressure_drop':      [90.007389 * MMHG, 11.250924 * MMHG],
    'resistance_factor':  [1.0, 1.0],
    'periphery_exponent': [1.0, 2.0],
    # the pericardium (Augustin et al., eqs. A.29-A.31): p = p_ref (V / V_ref)^k added to
    # the pressure of the chambers of zero dimension, V the blood and the walls of the four
    # chambers and the septum. The reference's tool gives no values; fitted on its output
    # (10 beats, 7331 points): k = 10, 0.07957 mmHg (10.609 Pa) at 500 mL, largest error
    # 0.0006 mmHg (the rounding of its output). 0 here, no pericardium: the default of
    # the model before it, and a cavity of the solid has its own (add_support)
    'pericardium_pressure': 0.0,
    'pericardium_volume':   500.0e-6,
    'pericardium_exponent': 10.0,
    # the septum: its wall (in the volume of the pericardium too) and, with TriSeg, its
    # reference area (the default of the reference's tool)
    'septum_wall_volume':   41.0e-6,
    'septum_reference_area': 5000.0e-6,
}
# the pressure of the pericardium fitted on the reference's tool, at pericardium_volume
PERICARDIUM_PRESSURE = 0.07957334 * MMHG
# the sarcomere (um): reference length, series element at isometric contraction, length of
# zero active and of zero passive stress, passive length scale
LS_REF, LS_ISO, LS_ACT0, LS_PAS0, DLS_PAS = 2.0, 0.04, 1.51, 1.8, 0.6


class CircAdapt(AbstractCirculation):
    """
    class CircAdapt
    Four chambers, the aorta (AO), the pulmonary artery (AP), the venae cavae (VC) and the
    pulmonary veins (VP), joined in a ring by six valves (aortic AV, pulmonary PV, mitral
    MV, tricuspid TV, systemic and pulmonary venous orifices SO and PO) and two peripheral
    beds. The blood is conserved exactly. The state: the eight volumes, the six flows
    through the valves, and the length of the contractile element and the contractility of
    each chamber of zero dimension.
      * tubes: pressure from the volume (eq. 22), wave impedance (eq. 24);
      * peripheral beds: q = q_ref (dp / (r dp_ref))^k (eq. 52);
      * valves: inertia and Bernoulli loss (eqs. 57-63), the area of a closing valve shrinks
        with its flow (eq. 59) to its leak area, which a backward flow passes; the valves
        of the heart do not leak, the venous orifices SO and PO are open both ways;
      * a chamber of zero dimension: a sphere whose wall is a sarcomere (eqs. 25-43), with a
        dead area made of its two valves; pressure from the fibre stress by Laplace's law.
      * a chamber that is a cavity of the solid has the pressure of the solid and no wave
        impedance; its volume follows the flows, as that of the solid does.
    The pressures at the port of a tube or of a chamber add its impedance times its net
    inflow (eq. 55). The septum (TriSeg) is not modelled: a solid ventricle and a
    ventricle of zero dimension do not interact. The pericardium (eqs. A.29-A.31 of
    Augustin et al.) is off by default: give pericardium_pressure (Pa at
    pericardium_volume; PERICARDIUM_PRESSURE is the value of the reference's tool). It
    acts on the chambers of zero dimension; its volume has the cavities of the solid too.
    The pressures of the solid are linear in time during a step. The equations are
    integrated by the classical Runge-Kutta method with steps of at most substep; the
    derivative of the flows with respect to the pressures by differences, in one pass.

    config:
        cavities: the chambers that are cavities of the solid, in its order (default ['LV'])
        parameters: values that replace those of DEFAULTS (SI units). A cycle_length
            without an activation_time also sets the one of the ventricles to half of it
        substep: the longest step of the integration (s, default 1e-4)
        units: how many Pa, m^3 and s are one unit of pressure, volume and time of the
            solid (default 1e3, 1e-9, 1e-3: kPa, mm^3, ms)
        pressures: of the cavities at the beginning (units of the solid, default 0)
        chamber_impedance: the wave impedance of the chambers of zero dimension at their
            ports (eq. 39, default True); a cavity of the solid has none
        triseg: the ventricles as three walls, LV free wall, RV free wall and septum, that
            meet at a junction circle (Lumens et al. 2009; Augustin et al., Appendix A.4;
            default False: two spheres). Only with both ventricles of zero dimension. The
            septum has the sarcomere and the activation of the left ventricle. The junction
            is solved to the balance of the tensions at every evaluation, as the reference's
            tool does (it agrees to 1.6 mL; with the relaxation of eq. A.26, 5.8 mL)
    With no cavity the model runs alone: see advance.
    """

    def __init__(self, config: dict = None):
        self._cavities : list       = ['LV']
        self._parameters : dict     = {}
        self._substep : float       = 1.0e-4
        self._units : tuple         = (1.0e3, 1.0e-9, 1.0e-3)
        self._pressures : list      = None
        self._chamber_impedance : bool = True
        self._triseg : bool         = False
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        try:
            unknown = set(self._parameters.keys()) - set(DEFAULTS.keys())
            if len(unknown) > 0:
                raise ValueError('CircAdapt: unknown parameters {}'.format(sorted(unknown)))
            for name in self._cavities:
                if name not in CHAMBERS:
                    raise ValueError('CircAdapt: {} is not one of the chambers {}'.format(name, CHAMBERS))
            if self._triseg and ('LV' in self._cavities or 'RV' in self._cavities):
                # a ventricle of the solid has its own septum (Augustin et al., Appendix A.4)
                raise ValueError('CircAdapt: TriSeg needs both ventricles of zero dimension')
            if len(set(self._cavities)) != len(self._cavities):
                raise ValueError('CircAdapt: a chamber is given twice in {}'.format(self._cavities))
            area = np.asarray(self._parameters.get('valve_area', DEFAULTS['valve_area']), dtype=np.float64)
            leak = np.asarray(self._parameters.get('valve_leak_area', self.__open_orifices(area)), dtype=np.float64)
            if np.any(leak < 0.0) or np.any(leak > area):
                raise ValueError('CircAdapt: a leak area must be between 0 and the area of its valve')
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
        values = dict(DEFAULTS)
        if 'cycle_length' in self._parameters and 'activation_time' not in self._parameters:
            # the reference's tool scales the activation of the ventricles with the cycle
            # (0.425 s is half of 0.85 s) and keeps the one of the atria: at 0.6 s its active
            # stress lasts 282 ms in the left ventricle and 152 ms in the atrium, as with
            # 0.3 s and 0.15 s here; with 0.425 s the peak pressure of the left ventricle
            # was 102 mmHg against its 114
            half = 0.5 * float(self._parameters['cycle_length'])
            values['activation_time'] = [half, half] + list(DEFAULTS['activation_time'][2:])
        if 'valve_leak_area' not in self._parameters:
            values['valve_leak_area'] = self.__open_orifices(np.asarray(self._parameters.get('valve_area', DEFAULTS['valve_area'])))
        values.update(self._parameters)
        self._values : dict          = {name: np.array(value, dtype=np.float64) for name, value in values.items()}
        k = len(self._cavities)
        # columns of the cavities of the solid among the chambers; 1 for a chamber of zero
        # dimension, 0 for a cavity
        self._index : np.ndarray     = np.array([CHAMBERS.index(name) for name in self._cavities], dtype=np.int64)
        self._alone : np.ndarray     = np.ones(4)
        self._alone[self._index]     = 0.0
        self._impedance : np.ndarray = self._alone * (1.0 if self._chamber_impedance else 0.0)
        # the dead area of a chamber is the area of its valves (an inflow and an outflow)
        area = self._values['valve_area']
        self._dead : np.ndarray      = np.array([area[0] + area[2], area[1] + area[3], area[2] + area[5], area[3] + area[4]])
        self._valve_length : np.ndarray = self._values['valve_length']
        # the valves that pass a backward flow: only for the others is the flow kept >= 0
        self._leaky : np.ndarray     = self._values['valve_leak_area'] > 0.0
        # the state at the beginning of the step, its time (s) and the pressures of the
        # cavities then (Pa)
        self._y : np.ndarray         = np.concatenate([self._values['chamber_volume'],
                                                       self._values['tube_area'] * self._values['tube_length'],
                                                       np.zeros(6), np.full(4, 1.9), np.zeros(4)])
        if self._triseg:
            # the septal midwall volume and the radius of the junction at the balance of the
            # tensions, and the sarcomere of the septum as those of the ventricles
            self._y        = np.concatenate([self._y, [0.0, 0.0, 1.9, 0.0]])
            self._y[22:24] = self._balance(self._y[None, :])[0]
        self._time : float           = 0.0
        self._dt : float             = None
        self._start : np.ndarray     = np.zeros(k) if self._pressures is None else np.asarray(self._pressures, dtype=np.float64) * self._units[0]
        # the last solution of flow: its pressures and the state at the end of the step
        self._last : tuple           = None
        self._history : list         = []

    def ncavities(self) -> int:
        return(len(self._cavities))

    def parameter(self, name: str) -> np.ndarray:
        """ parameter(name) returns the value of a parameter of DEFAULTS in this model (SI) """
        return(self._values[name])

    def cavities(self) -> list:
        """ cavities() returns the chambers that are cavities of the solid """
        return(self._cavities)

    def set_cavity_volumes(self, volumes: np.ndarray):
        """ set_cavity_volumes(volumes) gives the volumes of the cavities of the solid (its
            units) to the chambers that they are """
        self._y[self._index] = np.asarray(volumes, dtype=np.float64) * self._units[1]
        # a finish_step at the pressures of the last flow took its state, of the old volumes
        self._last = None

    def set_time(self, time: float):
        """ set_time(time) sets the time of the model (units of the solid): the phase of the
            beat of its chambers. Joined to a solid (set_circulation) the time is that of
            the solid, given at every step (begin_step) """
        self._time = time * self._units[2]
        # a finish_step at the pressures of the last flow took its state, of the old time
        self._last = None

    def _tubes(self, V: np.ndarray) -> tuple:
        """ pressure, area and wave impedance of the tubes of volumes V, (B,4) """
        v      = self._values
        area   = V / v['tube_length']
        ratio  = (v['tube_wall_area'] + 2.0 * area) / (v['tube_wall_area'] + 2.0 * v['tube_area'])
        p      = v['tube_pressure'] * ratio**((v['tube_exponent'] - 3.0) / 3.0)
        Z      = np.sqrt(2.0 * v['blood_density'] * p * (v['tube_exponent'] - 3.0) / (3.0 * area * (v['tube_wall_area'] + 2.0 * area)))
        return(p, area, Z)

    def _pericardium(self, V: np.ndarray) -> np.ndarray:
        """ the pressure of the pericardium (B,1) for the chamber volumes V (B,4), eqs.
            A.29, A.30 """
        v      = self._values
        volume = V.sum(axis=1, keepdims=True) + v['wall_volume'].sum() + v['septum_wall_volume']
        return(v['pericardium_pressure'] * (volume / v['pericardium_volume'])**v['pericardium_exponent'])

    def _fibre(self, Ef: np.ndarray, Lsc: np.ndarray, C: np.ndarray, active: np.ndarray, passive: np.ndarray) -> tuple:
        """ stress, its derivative by the strain and sarcomere length of fibres of natural
            strain Ef (eqs. 29-32 of Augustin et al., Appendix A.2) """
        Ls      = LS_REF * np.exp(Ef)
        Lnorm   = np.maximum(1.0e-4, Lsc / LS_ACT0 - 1.0)
        tension = LS_ACT0 * active * C * Lnorm * (Ls - Lsc) / LS_ISO
        stretch = Ls / LS_PAS0
        ktitin  = 2.0 * LS_REF / DLS_PAS
        stress  = tension + 0.01 * active * (stretch**ktitin - 1.0) + 0.0349 * passive * (stretch**10 - 1.0)
        dstress = LS_ACT0 * active * C * Lnorm * Ls / LS_ISO \
            + 0.01 * ktitin * active * stretch**ktitin + 0.349 * passive * stretch**10
        return(stress, dstress, Ls)

    def _walls(self, y: np.ndarray, junction: np.ndarray) -> tuple:
        """ TriSeg (Augustin et al., Appendix A.4): for the LV free wall, the RV free wall
            and the septum (B,3), with the septal midwall volume and the junction radius
            junction (B,2): axial and radial tensions, midwall volume, sarcomere length,
            contractile area and sheet stiffness """
        v      = self._values
        wall   = np.array([v['wall_volume'][0], v['wall_volume'][1], v['septum_wall_volume']])
        ref    = np.array([v['reference_area'][0], v['reference_area'][1], v['septum_reference_area']])
        dead   = np.array([self._dead[0], self._dead[1], 0.0])
        active = np.array([v['active_stress'][0], v['active_stress'][1], v['active_stress'][0]])
        passive = np.array([v['passive_stress'][0], v['passive_stress'][1], v['passive_stress'][0]])
        Vsv, r = junction[:, 0], junction[:, 1]
        half   = 0.5 * (wall[:2] + wall[2])
        # the cap volumes: the LV free wall is convex to -x, the RV free wall to +x
        Vm     = np.stack([Vsv - y[:, 0] - half[0], Vsv + y[:, 1] + half[1], Vsv], axis=1)
        # x^3 + 3 r^2 x = 6 Vm / pi (Cardano)
        a      = 3.0 * Vm / np.pi
        q      = np.cbrt(a + np.sqrt(a * a + r[:, None]**6))
        x      = q - r[:, None]**2 / q
        total  = x * x + r[:, None]**2
        Am     = np.maximum(np.pi * total - dead, 1.0e-6)
        Lsc    = np.concatenate([y[:, 14:16], y[:, 24:25]], axis=1)
        C      = np.concatenate([y[:, 18:20], y[:, 25:26]], axis=1)
        stress, dstress, Ls = self._fibre(0.5 * np.log(Am / ref), Lsc, C, active, passive)
        T      = stress * wall / (2.0 * Am)
        Tx     = T * 2.0 * x * r[:, None] / total
        Ty     = T * (r[:, None]**2 - x * x) / total
        kappa  = wall / (4.0 * Am**2) * (dstress - 2.0 * stress)
        return(Tx, Ty, Vm, Ls, kappa)

    def _balance(self, y: np.ndarray, steps: int = 60) -> np.ndarray:
        """ the junction (B,2) at which the tensions balance, by Newton from a flat septum """
        v     = self._values
        lv    = y[:, 0] + 0.5 * (v['wall_volume'][0] + v['septum_wall_volume'])
        J     = np.stack([np.zeros_like(lv), np.cbrt(3.0 * lv / (2.0 * np.pi))], axis=1)
        for _ in range(steps):
            J = J + self._junction_step(y, J)
        return(J)

    def _settle(self, y: np.ndarray) -> np.ndarray:
        """ the junction (B,2) at the balance of the tensions, by Newton from the one in
            the state y """
        junction = y[:, 22:24]
        for _ in range(20):
            step     = self._junction_step(y, junction)
            junction = junction + step
            if np.all(np.abs(step) <= 1.0e-10 * (np.abs(junction) + 1.0e-5)):
                break
        return(junction)

    def _junction_step(self, y: np.ndarray, junction: np.ndarray) -> np.ndarray:
        """ the Newton increment (B,2) of the junction toward the balance of the axial and
            radial tensions (eqs. A.24, A.25), its derivative by differences """
        def f(J):
            Tx, Ty = self._walls(y, J)[:2]
            return(np.stack([Tx.sum(axis=1), Ty.sum(axis=1)], axis=1))
        f0    = f(junction)
        # steps of 1e-6 of the septal volume (at least 1e-5 m^3, 10 mL) and of the radius
        scale = np.stack([np.abs(junction[:, 0]) + 1.0e-5, junction[:, 1]], axis=1) * 1.0e-6
        cols  = []
        for k in range(2):
            moved       = junction.copy()
            moved[:, k] += scale[:, k]
            cols.append((f(moved) - f0) / scale[:, k:k + 1])
        jac   = np.stack(cols, axis=2)
        return(-np.linalg.solve(jac, f0[..., None])[..., 0])

    def _chambers(self, V: np.ndarray, Lsc: np.ndarray, C: np.ndarray) -> tuple:
        """ pressure, flow area, wave impedance and sarcomere length of chambers of volumes
            V, contractile lengths Lsc and contractilities C, (B,4) """
        v       = self._values
        wall    = v['wall_volume']
        # the volumes of the cavities of the solid can be anything: a sphere needs V > 0
        mid     = np.maximum(V, 1.0e-9) + 0.5 * wall
        Cm      = (4.0 * np.pi / (3.0 * mid))**(1.0 / 3.0)
        Am      = np.maximum(4.0 * np.pi / Cm**2 - self._dead, 1.0e-6)
        Ef      = 0.5 * np.log(Am / v['reference_area'])
        Ls      = LS_REF * np.exp(Ef)
        Lnorm   = np.maximum(1.0e-4, Lsc / LS_ACT0 - 1.0)
        active  = LS_ACT0 * v['active_stress'] * C * Lnorm * (Ls - Lsc) / LS_ISO
        stretch = Ls / LS_PAS0
        ktitin  = 2.0 * LS_REF / DLS_PAS
        passive = 0.01 * v['active_stress'] * (stretch**ktitin - 1.0) + 0.0349 * v['passive_stress'] * (stretch**10 - 1.0)
        stress  = active + passive
        # eqs. 32, 40: the stiffness of the wall, for the impedance
        dstress = LS_ACT0 * v['active_stress'] * C * Lnorm * Ls / LS_ISO \
            + 0.01 * ktitin * v['active_stress'] * stretch**ktitin + 0.349 * v['passive_stress'] * stretch**10
        kappa   = wall / (4.0 * Am**2) * (dstress - 2.0 * stress)
        p       = stress * wall * Cm / Am
        if v['pericardium_pressure'] != 0.0:
            # eqs. A.29-A.31; a cavity of the solid takes the pressure of the solid instead
            p      = p + self._alone * self._pericardium(V)
        length  = 2.0 * mid**(1.0 / 3.0)
        area    = (np.maximum(V, 1.0e-9) + 0.1 * wall) / length
        Z       = np.sqrt(v['blood_density'] * length * np.abs(kappa)) / (5.0 * area)
        return(p, area, Z, Ls)

    def _rhs(self, t: float, y: np.ndarray, cavity: np.ndarray) -> tuple:
        """ the derivative of the states y (B,22) at the time t (s) with the pressures of the
            cavities (B,k) (Pa), and the pressures of the compartments (B,8) """
        v          = self._values
        V, q       = y[:, :8], self._forward(y[:, 8:14])
        Lsc, C     = y[:, 14:18], y[:, 18:22]
        pc, Ac, Zc, Ls = self._chambers(V[:, :4], Lsc, C)
        if self._triseg:
            # the junction at the balance of the tensions, from the last one. The relaxation
            # of eq. A.26 (time constant 5 ms) instead was 5.8 mL away from the reference's
            # tool in the left ventricle (30 beats, the last one), the balance 1.6 mL
            junction = self._settle(y)
            Tx, _, Vm, Lw, kappa = self._walls(y, junction)
            pc[:, 0], pc[:, 1] = -2.0 * Tx[:, 0] / junction[:, 1], 2.0 * Tx[:, 1] / junction[:, 1]
            if v['pericardium_pressure'] != 0.0:
                pc[:, :2] += self._pericardium(V)
            # eqs. A.27, A.28 and A.19 with the free wall and the septum: the midwall volume
            # plus a twentieth of the walls (with V + 0.1 W of the spheres, 6.5 mL against
            # 1.6 mL in the left ventricle with the balance)
            wall    = v['wall_volume'][:2] + v['septum_wall_volume']
            middle  = np.maximum(V[:, :2], 1.0e-9) + 0.5 * wall
            length  = 2.0 * middle**(1.0 / 3.0)
            Ac[:, :2] = (middle + 0.05 * wall) / length
            Zc[:, :2] = np.sqrt(v['blood_density'] * length * np.abs(kappa[:, :2])) / (5.0 * Ac[:, :2])
            Ls        = np.concatenate([Lw[:, :2], Ls[:, 2:]], axis=1)
        pc[:, self._index] = cavity
        Zc         = Zc * self._impedance
        pt, At, Zt = self._tubes(V[:, 4:])
        p, A, Z    = np.concatenate([pc, pt], axis=1), np.concatenate([Ac, At], axis=1), np.concatenate([Zc, Zt], axis=1)
        drop       = pt[:, :2] - pt[:, 2:]
        periphery  = self._periphery(drop)
        net        = np.zeros_like(V)
        np.add.at(net, (slice(None), UPSTREAM), -q)
        np.add.at(net, (slice(None), DOWNSTREAM), q)
        net[:, 4] -= periphery[:, 0]
        net[:, 6] += periphery[:, 0]
        net[:, 5] -= periphery[:, 1]
        net[:, 7] += periphery[:, 1]
        port       = p + Z * net
        dp         = port[:, UPSTREAM] - port[:, DOWNSTREAM]
        ends       = np.minimum(A[:, UPSTREAM], A[:, DOWNSTREAM])
        opened     = np.minimum(v['valve_area'], ends)
        leak       = np.minimum(v['valve_leak_area'], ends)
        # eq. 59: a valve with forward flow against the pressure closes as its flow stops,
        # from its open area to its leak area; with the pressure backward and no forward
        # flow, only the leak area is left
        x          = 40.0 * v['blood_density'] * q * np.abs(q) / opened**2
        closing    = np.sqrt(np.maximum(x / np.maximum(np.sqrt(x * x + dp * dp), 1.0e-300), 0.0))
        area       = np.where(dp >= 0.0, opened, np.where(q > 0.0, leak + closing * (opened - leak), leak))
        flowing    = area > 1.0e-16
        area       = np.where(flowing, area, opened)
        # eqs. 58, 62, 63: the Bernoulli loss has the sign of the flow, and the area it
        # comes from is that of the compartment upstream of the flow
        source     = np.where(q >= 0.0, A[:, UPSTREAM], A[:, DOWNSTREAM])
        beta       = 0.5 * v['blood_density'] * np.maximum(1.0 / area**2 - 1.0 / source**2, 0.0)
        # the inertance of the released CircAdapt 2015 source: the valve and half a
        # diameter of each compartment it joins, times 1.5, not the valve alone of eq. 62.
        # It matters once blood flows back through the venous orifices: against the
        # reference's tool (30 beats, last one), the largest volume error of a chamber is
        # 1.7 mL with it, 8.7 mL (14 mL in the RA) without
        alpha      = 1.5 * v['blood_density'] * (self._valve_length / area
                                                  + 0.5 * (1.0 / np.sqrt(A[:, UPSTREAM]) + 1.0 / np.sqrt(A[:, DOWNSTREAM])))
        dq         = np.where(flowing, (dp - beta * q * np.abs(q)) / alpha, 0.0)
        # a closed valve that does not leak stays closed until the pressure opens it
        dq         = np.where((y[:, 8:14] <= 0.0) & (dq < 0.0) & ~self._leaky, 0.0, dq)
        # eqs. 27, 28: the sarcomeres of the chambers of zero dimension
        dLsc       = v['shortening_velocity'] * ((Ls - Lsc) / LS_ISO - 1.0) * self._alone
        dC         = self._contraction(t, Lsc, C) * self._alone
        if self._triseg:
            # the septum contracts as the left ventricle; the junction is not integrated
            # (its slots keep the last balance, the start of the next one)
            dJ   = np.zeros_like(junction)
            Lsv, Csv = y[:, 24:25], y[:, 25:26]
            dLsv = v['shortening_velocity'][0] * ((Lw[:, 2:3] - Lsv) / LS_ISO - 1.0)
            dCsv = self._contraction(t, np.repeat(Lsv, 4, axis=1), np.repeat(Csv, 4, axis=1))[:, :1]
            return(np.concatenate([net, dq, dLsc, dC, dJ, dLsv, dCsv], axis=1), p)
        return(np.concatenate([net, dq, dLsc, dC], axis=1), p)

    @staticmethod
    def __open_orifices(area: np.ndarray) -> list:
        """ the default leak areas: zero for the four valves, the whole area of the venous
            orifices SO and PO, which the reference's tool keeps open both ways. A fixed
            500 mm^2 refused a smaller orifice and closed part of a larger one """
        return([0.0, 0.0, 0.0, 0.0, float(area[4]), float(area[5])])

    def _periphery(self, drop: np.ndarray) -> np.ndarray:
        """ _periphery(drop) returns the flows through the systemic and the pulmonary beds
            for the drops of pressure across them (Pa), q = q_ref (dp / (r dp_ref))^k: a
            resistance factor r > 1 lowers the flow, as in the reference's tool. With r dp
            instead, the factors 2 and 1.5 gave 168.3 and 143.7 mL/s at the start where
            the tool gives 42.1 and 28.4 """
        v = self._values
        return(v['reference_flow'] * np.sign(drop) * np.abs(drop / (v['resistance_factor'] * v['pressure_drop']))**v['periphery_exponent'])

    def _forward(self, q: np.ndarray) -> np.ndarray:
        """ _forward(q) returns the flows q (B,6) with those through the valves that do not
            leak kept >= 0 """
        return(np.where(self._leaky, q, np.maximum(q, 0.0)))

    def _contraction(self, t: float, Lsc: np.ndarray, C: np.ndarray) -> np.ndarray:
        """ dC/dt of the chambers at the time t (s), eq. 28 """
        v      = self._values
        since  = np.mod(t - v['activation_delay'], v['cycle_length'])
        Lnorm  = np.maximum(1.0e-4, Lsc / LS_ACT0 - 1.0)
        rise   = 0.55 * v['rise_time_ratio'] * v['activation_time']
        decay  = 0.33 * v['decay_time_ratio'] * v['activation_time']
        during = (0.65 + 1.0570 * Lnorm) * v['activation_time']
        x      = np.minimum(8.0, np.maximum(0.0, since / rise))
        frise  = 0.02 * x**3 * (8.0 - x)**2 * np.exp(-x) / rise
        y      = (since - during) / decay
        fdecay = 0.5 * (1.0 + np.sin(np.sign(y) * np.minimum(0.5 * np.pi, np.abs(y)))) / decay
        return(frise * np.tanh(0.75 * 9.1204 * Lnorm**2) - fdecay * C)

    def _integrate(self, y: np.ndarray, t: float, dt: float, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """ the states at t+dt from y at t (s), with the pressures of the cavities linear
            from start (k,) to end (B,k), one row per row of end """
        steps = max(1, int(np.ceil(dt / self._substep - 1.0e-9)))
        h     = dt / steps
        Y     = np.repeat(y[None, :], end.shape[0], axis=0)
        for n in range(steps):
            p0, ph, p1 = [start + s * (end - start) for s in (n / steps, (n + 0.5) / steps, (n + 1.0) / steps)]
            k1 = self._rhs(t + n * h, Y, p0)[0]
            k2 = self._rhs(t + (n + 0.5) * h, Y + 0.5 * h * k1, ph)[0]
            k3 = self._rhs(t + (n + 0.5) * h, Y + 0.5 * h * k2, ph)[0]
            k4 = self._rhs(t + (n + 1.0) * h, Y + h * k3, p1)[0]
            Y  = Y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # through a valve that does not leak, a flow that would turn back stops
            Y[:, 8:14] = self._forward(Y[:, 8:14])
            if self._triseg:
                Y[:, 22:24] = self._settle(Y)
        if not np.all(np.isfinite(Y)):
            raise RuntimeError('CircAdapt: the integration failed; reduce the substep')
        return(Y)

    def begin_step(self, time: float, dt: float):
        self._time, self._dt = time * self._units[2], dt * self._units[2]
        self._last = None

    def flow(self, pressures: np.ndarray) -> tuple:
        k     = self.ncavities()
        p     = np.asarray(pressures, dtype=np.float64) * self._units[0]
        # differences of 1e-6 of the pressure scale: the flows are smooth in the pressures,
        # and the error of the derivative only slows Newton down
        delta = 1.0e-6 * max(1.0e3, float(np.abs(p).max()))
        end   = np.repeat(p[None, :], k + 1, axis=0) + np.vstack([np.zeros(k), delta * np.eye(k)])
        Y     = self._integrate(self._y, self._time, self._dt, self._start, end)
        self._last = (p.copy(), Y[0].copy())
        # the mean flow out of each cavity in the units of the solid
        scale = self._units[1] / self._units[2]
        Q     = -(Y[:, self._index] - self._y[self._index]) / self._dt / scale
        dQ    = (Q[1:] - Q[0]).T / (delta / self._units[0])
        return(Q[0], dQ)

    def finish_step(self, pressures: np.ndarray):
        p = np.asarray(pressures, dtype=np.float64) * self._units[0]
        if self._last is None or not np.array_equal(self._last[0], p):
            self._last = (p, self._integrate(self._y, self._time, self._dt, self._start, p[None, :])[0])
        self._y, self._start = self._last[1], p
        self._time          += self._dt
        self._last           = None
        self._record()

    def _record(self):
        _, p = self._rhs(self._time, self._y[None, :], self._start[None, :])
        self._history.append(np.concatenate([[self._time], p[0], self._y[:14]]))

    def advance(self, duration: float, record: float = None):
        """ advance(duration,record) runs the model alone (no cavity) for duration (units of
            the solid), recording every record (default: once, at the end) """
        if self.ncavities() > 0:
            raise ValueError('CircAdapt: advance runs a model without cavities; use an ElasticitySolver')
        total = duration * self._units[2]
        every = total if record is None else record * self._units[2]
        count = max(1, int(round(total / every)))
        for _ in range(count):
            self._y     = self._integrate(self._y, self._time, total / count, np.zeros(0), np.zeros((1, 0)))[0]
            self._time += total / count
            self._record()

    def state(self) -> tuple:
        return((self._y.copy(), self._time, self._start.copy(), len(self._history)))

    def set_state(self, state: tuple):
        self._y, self._time, self._start, count = state[0].copy(), state[1], state[2].copy(), state[3]
        self._last = None
        del self._history[count:]

    def volumes(self) -> np.ndarray:
        """ volumes() returns the volumes of the eight compartments (units of the solid), in
            the order of COMPARTMENTS """
        return(self._y[:8] / self._units[1])

    def blood_volume(self) -> float:
        """ blood_volume() returns the volume of all the blood (units of the solid) """
        return(float(self._y[:8].sum() / self._units[1]))

    def history(self) -> dict:
        """ history() returns, at the end of every step: time, pressure and volume of the
            eight compartments, flow through the six valves (units of the solid) """
        data = np.array(self._history).reshape(-1, 23)
        pu, vu, tu = self._units
        return({'time': data[:, 0] / tu, 'pressure': data[:, 1:9] / pu, 'volume': data[:, 9:17] / vu,
                'flow': self._forward(data[:, 17:23]) / (vu / tu), 'compartments': COMPARTMENTS, 'valves': VALVES})
