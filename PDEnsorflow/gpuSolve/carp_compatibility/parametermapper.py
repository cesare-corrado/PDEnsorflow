#!/usr/bin/env python
"""
    ParameterMapper: turns a resolved parameter store into gpuSolve settings.

    This is the only class that speaks both vocabularies. It owns

      * the registry of known keys, with their type and their default. A key
        that is not in the registry is an error, so a typo is reported instead
        of being silently ignored;
      * the defaults, which are the reference simulator's, not gpuSolve's, so a
        file that omits a key means what the same file would mean elsewhere.
        There are two exceptions. The ionic parameters: a cell parameter that no
        `im_param` mentions keeps the gpuSolve class default, because the ionic
        models are gpuSolve's own implementations and a script and a parameter
        file should agree. And `renumbering`, which defaults to 1: it only
        reorders the unknowns, and the time step is several times faster with
        it (see the REGISTRY entry);
      * the unit conversions, which are concentrated here so the rest of the
        package works in gpuSolve's units throughout.

    Units in, units out
    -------------------
    Conductivities arrive in S/m, node coordinates in micrometres, `dt` in
    microseconds and every other time in milliseconds. The reference monodomain
    reads

        div(sigma_m grad V) = beta (Cm dV/dt + I_ion) + beta I_tr

    so dividing by beta Cm leaves a diffusion coefficient sigma_m/(beta Cm) and
    an ionic term that carries no beta. Cm is not a separate parameter (it is
    folded into the cell model, i.e. 1 uF/cm^2), so with lengths in micrometres
    and time in milliseconds

        sigma [um^2/ms] = 1.0e5 * g [S/m] * g_mult / (beta [um^-1] * volFrac)

    The 1.0e5 is the product of the S/m -> mS/um conversion (1.0e-3) and the
    um^2 -> cm^2 factor (1.0e-8) that turns beta Cm into uF/um^3. beta and
    volFrac only ever appear multiplied together, so they are folded into ONE
    element property named `beta`, which keeps beta visible and per-element
    rather than pre-multiplied away.

    That formula divides by beta, which is dividing the equation by a function
    of space and is an identity only while beta is uniform. So only ONE value
    of it, reference_beta(), leaves the membrane side and divides the
    conductivity; the rest travels as the coefficient beta/beta_ref of the mass
    integral, which is where the equation puts it. See
    gpuSolve.physics.diffusion_tensor for the derivation. The sigma maps below
    are therefore undivided: the solver performs the single division.

    A transmembrane stimulus needs no conversion at all. Under operator
    splitting the reference adds `dt * pulse.strength` straight to Vm, which is
    what gpuSolve's forcing term I0 already does, so the strength passes
    through as the Stimulus intensity.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import re

from gpuSolve.carp_compatibility.mechanicskeys import MECHANICS_REGISTRY, MECHANICS_COUNTERS, TENSION_PLUGINS

from gpuSolve.ionic.mms2v import ModifiedMS2v
from gpuSolve.ionic.ms2v import MitchellSchaeffer2v
from gpuSolve.ionic.fenton4v import Fenton4v
from gpuSolve.ionic.courtemanche_ramirez_nattel import CourtemancheRamirezNattel
from gpuSolve.ionic.ten_tusscher_panfilov import TenTusscherPanfilov
from gpuSolve.ionic.tomek import Tomek
from gpuSolve.ionic.plugins.electroporation_debruin_krassowska98 import ElectroporationDeBruinKrassowska98
from gpuSolve.ionic.plugins.defib_ashihara_trayanova import DefibAshiharaTrayanova
from gpuSolve.ionic.ionicmodelwithplugins import PLUGIN_SEPARATOR
from gpuSolve.ionic.ionicmodelwithplugins import ACTIVE_PARAMETER
from gpuSolve.IO.writers.roewriter import tsav_label


# S/m and micrometres to um^2/ms, once beta (um^-1) has divided it out.
CONDUCTIVITY_TO_UM2_PER_MS : float = 1.0e5

# dt arrives in microseconds, every other time in milliseconds.
DT_MICROSECONDS_TO_MS : float = 1.0e-3

# Counter key of each indexed family. The names are irregular, so they are
# listed rather than derived.
ARRAY_COUNTERS = {'gregion': 'num_gregions',
                  'imp_region': 'num_imp_regions',
                  'phys_region': 'num_phys_regions',
                  'stim': 'num_stim',
                  'stimulus': 'num_stim',
                  'tsav': 'num_tsav',
                  'tsav_ext': 'num_tsav',
                  'lats': 'num_LATs'}
# the families of the mechanics (mechanicskeys)
ARRAY_COUNTERS.update(MECHANICS_COUNTERS)

# Physics types of phys_region[].ptype (the reference's PHYSREG_* values).
# Intracellular electrics is what this monodomain front end solves; the
# extracellular domain only exists in a bidomain run, which it does not do;
# the others are physics it does not provide. The two references number type 2
# differently: eikonal in the one without mechanics, mechanics (and 3
# hemodynamics) in the one with it, whose keys the mechanics reads. So 2 is the
# solid when mechDT > 0 asks for one, and the eikonal otherwise.
PHYSICS_REGION_TYPES = {0: 'intracellular electrics',
                        1: 'extracellular electrics',
                        2: 'eikonal',
                        3: 'hemodynamics',
                        5: 'Laplace',
                        6: 'EMI'}
PHYSREG_INTRA_ELEC : int = 0
PHYSREG_EXTRA_ELEC : int = 1
PHYSREG_MECHANICS : int = 2

# The format accepts at most this many save times.
MAX_SAVE_TIMES : int = 50

# Base name of the files written by interval checkpointing (chkpt_intv); the
# time of the checkpoint is appended to it.
CHECKPOINT_BASENAME : str = 'checkpoint'

# Values of state_format: the reference's binary state file in its format 1 or
# 3, or gpuSolve's own checkpoint.
STATE_FORMATS : tuple = ('roe1', 'roe3', 'pkl')

# Cell models. `MitchellSchaeffer` covers both variants: a_crit is 0 by default,
# which is the plain model, and non-zero selects the modified one.
IONIC_MODELS = {'mMS': ModifiedMS2v,
                'MitchellSchaeffer': None,
                'Courtemanche': CourtemancheRamirezNattel,
                'tenTusscherPanfilov': TenTusscherPanfilov,
                'Tomek': Tomek,
                'Fenton': Fenton4v}

# Names the reference accepts for a model this library already provides under
# another name, as {name in the input: name in IONIC_MODELS}. An installation
# of the other simulator may carry a fork of a `.model` file whose only change
# is to expose parameters the gpuSolve class already has, and every file of
# that study then names the fork; reading them must not mean editing them.
#
# An alias is only admissible when the two really are the same model: the same
# state variables in the same order, and parameters with the same names and the
# same meaning. A fork that changes the equations needs its own class, because
# an alias for it would silently run different physics (see
# ParameterMapper.__collect_notes, which reports every substitution in the run
# banner so that it is never silent).
#
# Tomek19: a fork that exposes the base conductances and the drug coefficients
# as parameters (GNa, GNaL_b, GK1_b, GKr_b, GKs_b, Gto_b, PCa_b, CoefGNa,
# CoefGNaL, CoefK1, CoefKr, CoefKs, Coefto, CoefCaL), where the reference
# Tomek exposes only the cell type. gpuSolve's Tomek carries exactly those
# parameters, with the same names and the same defaults, and the same
# Coef x cell-type factor x base product, so the two are one model.
IONIC_MODEL_ALIASES = {'Tomek19': 'Tomek'}


def canonical_model_name(name: str) -> str:
    """ canonical_model_name(name) returns the name IONIC_MODELS knows a cell
        model by: the name itself, or what IONIC_MODEL_ALIASES maps it to
    """
    return(IONIC_MODEL_ALIASES.get(name, name))


# Cell types a model can be switched to with the `flags=<TYPE>` item of
# im_param, by model name. The reference re-initialises the model parameters
# for the flag BEFORE it applies the other modifiers, so `GKs*1.5,flags=ENDO`
# scales the ENDO default. Each region may ask for its own type: the types
# reach the model as the per-node parameter CELL_TYPE_PARAMETER, and each
# modifier is resolved against the default of the region's own type (see
# ParameterMapper.ionic_parameter_maps), which gives the same order. A model that is
# not listed here has no cell types, and a flags item on it is an error, as it
# is in the reference.
# How much a type actually changes depends on the model: tenTusscherPanfilov
# stores the effective GKs and Gto, so its defaults differ by type, while Tomek
# stores base conductances and applies the type factors itself, so for it only
# CELL_TYPE_PARAMETER depends on the type. Both are expressed through
# cell_type_default(), which is why this table needs no per-model exception.
IONIC_CELL_TYPES = {'tenTusscherPanfilov': ('EPI', 'MCELL', 'ENDO'),
                    'Tomek':               ('EPI', 'MCELL', 'ENDO')}

# Cell type of a model listed in IONIC_CELL_TYPES when im_param has no flags
# item: the model's own default.
DEFAULT_CELL_TYPE = {'tenTusscherPanfilov': 'EPI',
                     'Tomek':               'ENDO'}

# The per-node parameter that carries the cell type of a model listed in
# IONIC_CELL_TYPES. The model provides cell_type_default(pname, type), which
# gives the numeric id of a type for this name and each parameter's default.
CELL_TYPE_PARAMETER : str = 'celltype'

# The im_param item that selects a cell type rather than modifying a parameter.
IM_PARAM_FLAGS : str = 'flags='

# The region ID that Triangulation.point_region_ids() gives a node no region
# reaches. The per-node parameter maps must carry a value for it, or the lookup
# that resolves a 'region' property node by node raises on such a node.
NODAL_DEFAULT_TAG : int = -1

# The value an `ID[j]` slot holds when the counter num_IDs promises it but the
# file never assigns it. It is the registry default of imp_region[].ID[], and
# the same value the reference leaves there before it warns about it. It is
# numerically NODAL_DEFAULT_TAG, which is why region_tags() drops it: the two
# mean entirely different things and must never meet in one tag list.
UNSET_REGION_ID : int = -1

# Ionic plugins for imp_region[].plugins, by the name the parameter file uses.
IONIC_PLUGINS = {'Electroporation_DeBruinKrassowska98': ElectroporationDeBruinKrassowska98,
                 'Defib_AshiharaTrayanova':             DefibAshiharaTrayanova}

# Separates the plugin names in imp_region[].plugins, and their parameter
# lists in imp_region[].plug_param.
PLUGIN_LIST_SEPARATOR : str = ':'

# parab_solve value of the theta method (the reference's Crank-Nicolson,
# its default); the only scheme gpuSolve implements for the diffusion step.
PARAB_SOLVE_THETA : int = 1

# The range of theta the reference accepts. Values outside it but inside
# (0, 1] are run, with a note, because theta = 1 (implicit Euler) is useful.
THETA_REFERENCE_MIN : float = 0.1
THETA_REFERENCE_MAX : float = 0.99

# Output basename of a LAT detector whose entry names none. The format builds
# that default from LAT_ID[measurand], so LAT_ID[0] (the transmembrane name)
# overrides it; this is the value of LAT_ID[0] in the format being matched.
DEFAULT_LAT_ID : str = 'vm_act'

# Label of a stimulus that the input leaves unnamed; the index is appended.
# It is the reference simulator's own label, for either stimulus family, so a
# message about a stimulus names the same one in the logs of both solvers.
DEFAULT_STIM_NAME : str = 'Stimulus_'

# Cell-parameter names that differ between the two vocabularies. Everything
# else (tau_in, tau_out, tau_open, tau_close) is spelled the same way.
IM_PARAM_ALIASES = {'V_gate': 'u_gate',
                    'a_crit': 'u_crit',
                    'V_min': 'vmin',
                    'V_max': 'vmax'}

# The operator characters that end a cell-parameter name in an `im_param` item.
# `=` assigns, the other four modify the cell model default in place, which is
# why the name is cut at the FIRST of them: `GNa*0.3` is a scaling of GNa, not a
# parameter called "GNa*0".
PARAM_MOD_OPERATORS : str = '=+-/*'

# The registry. Each entry is (type, default, actuated). `actuated` False means
# the key is accepted and reported but cannot change what gpuSolve computes.
# `None` as a default marks one that is derived from other keys at resolve time.
REGISTRY = {
    'meshname':                     ('str',   'project', True),
    'simID':                        ('str',   'OUTPUT',  True),
    'dt':                           ('float', 5.0,       True),
    'tend':                         ('float', 100.0,     True),
    'spacedt':                      ('float', 3.0,       True),
    'timedt':                       ('float', 1.0,       True),
    'vofile':                       ('str',   'vm',      True),
    'gridout_i':                    ('int',   0,         True),
    # the one default that is NOT the reference's (0): node renumbering only
    # reorders the unknowns, and the time step is several times faster with it
    # on a mesh in the mesher's own order (see HeatSolver). Output keeps the
    # mesh numbering. renumbering = 0 restores the previous numerics.
    'renumbering':                  ('int',   1,         True),
    # gpuSolve-only, like `renumbering`: the file that caches the assembled
    # mass and stiffness matrices. Empty (the default) means no cache, so a
    # run that does not ask for one behaves exactly as before. A study that
    # calls the solver many times on the same mesh with the same
    # conductivities gives the same name to every invocation: the first writes
    # the file and the others read it, which skips the mesh connectivity and
    # the assembly (160 s of the 185 s of setup on a 4.0 M-node mesh).
    'matrix_cache':                 ('str',   '',        True),
    # gpuSolve-only: the format of the states saved by tsav and chkpt_intv.
    # roe1 is the reference's binary state file as its release 19.0 writes and
    # reads it, roe3 the format of its later releases; with either, an output
    # folder of one simulator restarts the other with no renaming. pkl is
    # gpuSolve's own checkpoint: it keeps the gates in float64, where the
    # reference's file rounds them to float32, so a restart from it repeats an
    # uninterrupted gpuSolve run exactly.
    'state_format':                 ('str',   'roe1',    True),
    'num_gregions':                 ('int',   1,         True),
    'num_imp_regions':              ('int',   1,         True),
    'num_stim':                     ('int',   0,         True),
    'cg_tol_parab':                 ('float', 1.0e-8,    True),
    'cg_maxit_parab':               ('int',   100,       True),
    'cg_norm_parab':                ('int',   0,         True),
    'bidm_eqv_mono':                ('int',   1,         True),
    'bidomain':                     ('int',   0,         False),
    'mass_lumping':                 ('int',   1,         False),
    'parab_solve':                  ('int',   1,         True),
    # weight of the new time level for parab_solve = 1. The reference accepts
    # 0.1 to 0.99; 1.0 (implicit Euler) is accepted here as well
    'theta':                        ('float', 0.5,       True),
    'operator_splitting':           ('int',   1,         False),
    'gregion[].name':               ('str',   '',        True),
    'gregion[].g_il':               ('float', 0.174,     True),
    'gregion[].g_it':               ('float', 0.019,     True),
    'gregion[].g_in':               ('float', 0.019,     False),
    'gregion[].g_el':               ('float', 0.625,     True),
    'gregion[].g_et':               ('float', 0.236,     True),
    'gregion[].g_en':               ('float', 0.236,     False),
    'gregion[].g_mult':             ('float', 1.0,       True),
    'gregion[].num_IDs':            ('int',   0,         True),
    'gregion[].ID':                 ('idset', '',        True),
    'gregion[].ID[]':               ('int',   -1,        True),
    'imp_region[].name':            ('str',   '',        True),
    'imp_region[].im':              ('str',   '',        True),
    'imp_region[].im_param':        ('str',   '',        True),
    'imp_region[].plugins':         ('str',   '',        True),
    'imp_region[].im_sv_init':      ('str',   '',        True),
    'imp_region[].plug_param':      ('str',   '',        True),
    'imp_region[].cellSurfVolRatio': ('float', 0.14,     True),
    'imp_region[].volFrac':         ('float', 1.0,       True),
    'imp_region[].num_IDs':         ('int',   0,         True),
    'imp_region[].ID':              ('idset', '',        True),
    'imp_region[].ID[]':            ('int',   -1,        True),
    # optional, as in the reference: with no physics region it makes one
    # intracellular region whose elements are those with a fibre direction
    'num_phys_regions':             ('int',   0,         True),
    'phys_region[].name':           ('str',   '',        True),
    'phys_region[].ptype':          ('int',   0,         True),
    'phys_region[].num_IDs':        ('int',   0,         True),
    'phys_region[].ID':             ('idset', '',        True),
    'phys_region[].ID[]':           ('int',   -1,        True),
    'stim[].name':                  ('str',   '',        True),
    'stim[].crct.type':             ('int',   0,         True),
    'stim[].pulse.strength':        ('float', 0.0,       True),
    # the pulse waveform. The reference defaults to the truncated exponential
    # (1) in both stimulus families, so a parameter file that says nothing
    # about the shape still asks for it; 0 is the square pulse.
    'stim[].pulse.shape':           ('int',   1,         True),
    'stim[].pulse.tau_edge':        ('float', 0.01,      True),
    'stim[].pulse.tau_plateau':     ('float', 1000.0,    True),
    'stim[].pulse.d1':              ('float', 1.0,       True),
    'stim[].pulse.bias':            ('float', 0.0,       True),
    # the strength of the second phase of a biphasic pulse, which only d1 < 1
    # selects. Stimulus refuses that pulse (it reverses the current, through an
    # extracellular electrode), so the key is accepted and never acted upon.
    'stim[].pulse.s2':              ('float', 0.0,       False),
    'stim[].ptcl.start':            ('float', 0.0,       True),
    'stim[].ptcl.duration':         ('float', None,      True),
    'stim[].ptcl.npls':             ('int',   None,      True),
    'stim[].ptcl.bcl':              ('float', None,      True),
    'stim[].elec.p0[]':             ('float', 0.0,       True),
    'stim[].elec.p1[]':             ('float', 0.0,       True),
    'stim[].elec.vtx_file':         ('str',   '',        True),
    # the legacy stimulus family. It is translated onto the same electrode and
    # protocol as stim[] (see ParameterMapper.stimuli); the defaults are the
    # reference's, a 100 um box with its corner at the origin.
    'stimulus[].name':              ('str',   '',        True),
    'stimulus[].stimtype':          ('int',   0,         True),
    'stimulus[].strength':          ('float', 0.0,       True),
    'stimulus[].start':             ('float', 0.0,       True),
    'stimulus[].duration':          ('float', None,      True),
    'stimulus[].tau_edge':          ('float', 0.01,      True),
    'stimulus[].tau_plateau':       ('float', 1000.0,    True),
    'stimulus[].d1':                ('float', 1.0,       True),
    'stimulus[].bias':              ('float', 0.0,       True),
    'stimulus[].s2':                ('float', 0.0,       False),
    'stimulus[].npls':              ('int',   None,      True),
    'stimulus[].bcl':               ('float', None,      True),
    'stimulus[].x0':                ('float', 0.0,       True),
    'stimulus[].y0':                ('float', 0.0,       True),
    'stimulus[].z0':                ('float', 0.0,       True),
    'stimulus[].xd':                ('float', 100.0,     True),
    'stimulus[].yd':                ('float', 100.0,     True),
    'stimulus[].zd':                ('float', 100.0,     True),
    'stimulus[].ctr_def':           ('int',   0,         True),
    'stimulus[].vtx_file':          ('str',   '',        True),
    'num_tsav':                     ('int',   0,         True),
    'tsav[]':                       ('float', None,      True),
    'tsav_ext[]':                   ('str',   None,      True),
    'write_statef':                 ('str',   'state',   True),
    'start_statef':                 ('str',   '',        True),
    'chkpt_start':                  ('float', 0.0,       True),
    'chkpt_intv':                   ('float', 0.0,       True),
    'chkpt_stop':                   ('float', None,      True),
    'prepacing_lats':               ('str',   '',        True),
    'prepacing_beats':              ('int',   0,         True),
    'prepacing_bcl':                ('float', -1.0,      True),
    'prepacing_stimdur':            ('float', 1.0,       True),
    'prepacing_stimstr':            ('float', 60.0,      True),
    'num_LATs':                     ('int',   0,         True),
    # the array of detector names the ID default is taken from. Only index 0,
    # the transmembrane name, can take effect here: index 1 names the Phie
    # detector, which needs an extracellular solve this front end does not do.
    'LAT_ID[]':                     ('str',   None,      True),
    'lats[].ID':                    ('str',   '',        True),
    'lats[].method':                ('int',   1,         True),
    'lats[].threshold':             ('float', -10.0,     True),
    'lats[].mode':                  ('int',   0,         True),
    'lats[].all':                   ('int',   1,         True),
    'lats[].start':                 ('float', 0.0,       True),
    # read and reported, but it cannot change the measured signal: Vm (0) is
    # the only quantity available, and an entry asking for Phie (1) is dropped
    # as the reference drops it without a bidomain run (see lat_detectors)
    'lats[].measurand':             ('int',   0,         False),
    # accepted so that files which set it run, but not acted upon: the mesh
    # reader takes no format switch
    'meshformat':                   ('int',   0,         False),
}

# the keys of the mechanics, with their own defaults and units (mechanicskeys)
REGISTRY.update(MECHANICS_REGISTRY)

# Keys of the legacy stimulus family that openCARP reads with the same meaning
# as a stim[] key, by the stim[] key they are translated onto.
LEGACY_STIM_KEYS = {'name': 'name',
                    'stimtype': 'crct.type',
                    'strength': 'pulse.strength',
                    'start': 'ptcl.start',
                    'duration': 'ptcl.duration',
                    'npls': 'ptcl.npls',
                    'bcl': 'ptcl.bcl',
                    'tau_edge': 'pulse.tau_edge',
                    'tau_plateau': 'pulse.tau_plateau',
                    'd1': 'pulse.d1',
                    'bias': 'pulse.bias',
                    'vtx_file': 'elec.vtx_file'}

# The waveform numbering of stim[].pulse.shape, by the Stimulus shape it
# selects. The legacy stimulus[] family carries no shape key: the reference
# shapes every one of its pulses as a truncated exponential.
PULSE_SHAPES = {0: 'square', 1: 'truncexp'}
LEGACY_PULSE_SHAPE : str = 'truncexp'

_INDEX = re.compile(r'\[(\d+)\]')


def pattern_of(key: str) -> str:
    """ pattern_of(key) replaces every [<integer>] with [] so a concrete key
        such as gregion[1].ID[2] can be looked up in the registry
    """
    return(_INDEX.sub('[]', key))


def indices_of(key: str) -> list:
    """ indices_of(key) returns the bracket indices of key, in order """
    return([int(m) for m in _INDEX.findall(key)])


def expand_idset(text: str) -> list:
    """ expand_idset(text) expands an aggregate tag list such as
        "100:200,203,300:2:400" into the explicit tags it names.
        The `from:to` form is INCLUSIVE at both ends, and `from:step:to` walks
        it with a stride. Blanks separate entries just as commas do.
    """
    tags : list = []
    for chunk in text.replace(',', ' ').split():
        parts = chunk.split(':')
        if len(parts) == 1:
            tags.append(int(parts[0]))
        elif len(parts) == 2:
            tags += list(range(int(parts[0]), 1 + int(parts[1])))
        elif len(parts) == 3:
            start, step, stop = int(parts[0]), int(parts[1]), int(parts[2])
            if step == 0:
                raise ValueError('zero stride in tag range "{}"'.format(chunk))
            tags += list(range(start, 1 + stop if step > 0 else stop - 1, step))
        else:
            raise ValueError('cannot read tag range "{}"'.format(chunk))
    return(tags)


def parse_im_param(text: str, aliases: dict = None) -> dict:
    """ parse_im_param(text, aliases) reads a "name<op>value,name<op>value"
        cell-parameter list and returns {name: (op, value, percent)} keyed by
        the gpuSolve parameter name. The value is NOT resolved here: `GNa*0.3`
        means "the model default scaled by 0.3", so the modifier has to travel
        as far as the point where the cell model, and therefore that default,
        is known. Use apply_param_mod() there.
        aliases renames parameters on the way in; it defaults to
        IM_PARAM_ALIASES, the cell-model renames. Plugin parameters pass {}:
        the plugins use the reference's own names.
    """
    params : dict = {}
    for chunk in text.split(','):
        item = chunk.strip().replace(' ', '')
        # a flags item selects a cell type, not a parameter; im_flags() reads it
        if len(item) == 0 or item.startswith(IM_PARAM_FLAGS):
            continue
        params.update([split_param_mod(item, aliases)])
    return(params)


def im_flags(text: str) -> str:
    """ im_flags(text) returns the value of the `flags=<TYPE>` item of an
        im_param list, or '' when there is none. Two flags items are an error:
        the reference would apply both in turn, and which one wins is not
        something a parameter file should rely on.
    """
    found : list = []
    for chunk in text.split(','):
        item = chunk.strip().replace(' ', '')
        if item.startswith(IM_PARAM_FLAGS):
            found.append(item[len(IM_PARAM_FLAGS):])
    if len(found) > 1:
        raise ValueError('im_param "{}" has more than one flags item'.format(text))
    return(found[0] if len(found) == 1 else '')


def split_param_mod(item: str, aliases: dict = None) -> tuple:
    """ split_param_mod(item, aliases) cuts a cell-parameter item at its FIRST
        operator and returns (gpuSolve name, (op, value, percent)).
        The name ends at the first of `= + - / *`, so `GNa*0.3` is the parameter
        GNa scaled by 0.3, and `GNa=0.3` assigns it outright. A trailing `%`
        makes the operand that percentage OF THE CURRENT VALUE. aliases is as
        in parse_im_param().
    """
    if aliases is None:
        aliases = IM_PARAM_ALIASES
    for ipos, char in enumerate(item):
        if char in PARAM_MOD_OPERATORS:
            name    = item[:ipos]
            operand = item[1 + ipos:]
            if len(name) == 0:
                raise ValueError('cannot read cell parameter "{}": no parameter name '
                                 'before "{}"'.format(item, char))
            percent = operand.endswith('%')
            if percent:
                operand = operand[:-1]
            try:
                value = float(operand)
            except ValueError:
                # strict on purpose: the reference simulator logs a malformed
                # modifier and silently keeps the default, which turns a typo
                # into a run that looks fine and is not the one that was asked
                # for.
                raise ValueError('cannot read cell parameter "{}": "{}" is not a '
                                 'number'.format(item, operand))
            return((aliases.get(name, name), (char, value, percent)))
    raise ValueError('cannot read cell parameter "{}": expected name=value, or a '
                     'modifier such as name*0.3'.format(item))


def apply_param_mod(base: float, modifier: tuple) -> float:
    """ apply_param_mod(base, modifier) resolves one (op, value, percent) triple
        against the cell model default `base` and returns the parameter value.
        A percentage operand is first turned into that fraction of `base`, so
        `GNa-10%` is base - 0.1 base and `GNa=10%` is 0.1 base.
    """
    op, value, percent = modifier
    if percent:
        value = base * value / 100.0
    if op == '=':
        return(value)
    if op == '*':
        return(base * value)
    if op == '/':
        return(base / value)
    if op == '+':
        return(base + value)
    return(base - value)


class ParameterMapper:
    """
    class ParameterMapper: maps a resolved parameter store onto gpuSolve.
    resolve() must be called once before any of the accessors below.
    """

    def __init__(self):
        self.__store : dict  = None
        self.__notes : list  = None
        self.__counts : dict = None

    # ---- resolution ---------------------------------------------------------
    def resolve(self, store: dict):
        """ resolve(store) validates every key of store and prepares the typed
            lookups. An unknown key stops the run here rather than being
            ignored, so a misspelled parameter is never silently inert.
        """
        try:
            self.__store  = store
            self.__notes  = []
            self.__validate()
            self.__counts = {}
            for prefix in ARRAY_COUNTERS:
                self.__counts[prefix] = self.__resolve_count(prefix)
            self.__collect_notes()
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def notes(self) -> list:
        """ notes() returns the lines to print in the run banner: every place
            where the resolved parameters ask for something gpuSolve does
            differently
        """
        return(self.__notes)

    def add_note(self, note: str):
        """ add_note(note) records a line for the run banner. The simulation
            runner uses it for what only shows up while the run is being built
            (a restart that overwrites an existing output file)
        """
        self.__notes.append(note)

    def assigned(self) -> list:
        """ assigned() returns the keys that the parameters assign, in their order """
        return(list(self.__store.keys()))

    def store(self) -> dict:
        """ store() returns a copy of the resolved parameters, {key: text}: what a run
            built from these parameters (e.g. the activation of a mechanics run) starts from """
        return(dict(self.__store))

    def count(self, prefix: str) -> int:
        """ count(prefix) returns the number of entries of an indexed family
            ('gregion', 'imp_region', 'stim', 'tsav' or 'lats')
        """
        return(self.__counts[prefix])

    def value(self, key: str):
        """ value(key) returns the typed value of key, falling back to the
            documented default when the key was never assigned
        """
        pattern = pattern_of(key)
        if pattern not in REGISTRY:
            raise ValueError('Unrecognized keyword {}'.format(key))
        vtype, default, _actuated = REGISTRY[pattern]
        raw = self.__store.get(key)
        if raw is None:
            return(default)
        return(self.__cast(raw, vtype, key))

    # ---- what the solver needs ---------------------------------------------
    def solver_config(self) -> dict:
        """ solver_config() returns the config dict of HeatSolver /
            MonodomainSolver. dt arrives in microseconds and is converted here,
            which is also why dt_per_plot is derived from spacedt in ms.
        """
        dt_ms   = self.value('dt') * DT_MICROSECONDS_TO_MS
        spacedt = self.value('spacedt')
        # at least one step between two recorded frames, whatever spacedt says
        dt_per_plot = max(1, int(round(spacedt / dt_ms)))
        return({'mesh_file_name': self.value('meshname'),
                'dt': dt_ms,
                'Tend': self.value('tend'),
                'dt_per_plot': dt_per_plot,
                'use_renumbering': self.value('renumbering') != 0,
                'theta': self.diffusion_theta()})

    def matrix_cache_file(self) -> str:
        """ matrix_cache_file() returns the name of the matrix cache file, or
            an empty string when no cache is asked for
        """
        return(self.value('matrix_cache'))

    def diffusion_theta(self) -> float:
        """ diffusion_theta() returns the theta of the diffusion step.
            parab_solve = 1 (the default) is the theta method with the `theta`
            key (0.5, Crank-Nicolson). The explicit (0) and second-order (2)
            schemes are not implemented; they fall back to implicit Euler
            (theta = 1), what every value gave before, with a note.
        """
        if self.value('parab_solve') != PARAB_SOLVE_THETA:
            return(1.0)
        theta = self.value('theta')
        if not (0.0 < theta <= 1.0):
            raise ValueError('theta = {}: must lie in (0, 1] (0.5 Crank-Nicolson, '
                             '1 implicit Euler)'.format(theta))
        return(theta)

    def solver_settings(self) -> dict:
        """ solver_settings() returns the ConjGrad settings. cg_norm_parab
            selects which stopping test is armed: 0 and 1 are absolute, 2 is
            relative and 3 arms both, which maps one to one onto the absolute
            and relative tolerances ConjGrad already carries. The disarmed one
            is set to 0.0, the value that can never fire.
        """
        norm = self.value('cg_norm_parab')
        tol  = self.value('cg_tol_parab')
        return({'toll': tol if norm in (0, 1, 3) else 0.0,
                'toll_rel': tol if norm in (2, 3) else 0.0,
                'maxiter': self.value('cg_maxit_parab')})

    def output_settings(self) -> dict:
        """ output_settings() returns where and how often to write results """
        return({'simID': self.value('simID'),
                'vofile': self.value('vofile'),
                'gridout_i': self.value('gridout_i'),
                'timedt': self.value('timedt')})

    def prepacing_settings(self) -> dict:
        """ prepacing_settings() returns the single-cell prepacing parameters,
            with every time in ms:
              'lats_file': the activation-time file that guides the distribution
              'beats':   how many beats to pace
              'bcl':     the basic cycle length of the prepacing train
              'stimdur': the duration of a prepacing stimulus
              'stimstr': its strength, in uA/uF
              'dt':      the integration step, the solver's own
            Prepacing is off unless bcl is positive, which is the reference's
            switch, and unless a file of activation times names where each cell
            sits in the activation sequence.
        """
        return({'lats_file': self.value('prepacing_lats'),
                'beats': self.value('prepacing_beats'),
                'bcl': self.value('prepacing_bcl'),
                'stimdur': self.value('prepacing_stimdur'),
                'stimstr': self.value('prepacing_stimstr'),
                'dt': self.value('dt') * DT_MICROSECONDS_TO_MS,
                'tend': self.value('tend')})

    def savestate_settings(self) -> dict:
        """ savestate_settings() returns when to save the state and what to resume
            from, with every time in ms:
              'save_times':   [(time, tsav_ext)], one per tsav, in the given order
              'write_statef': the base name of the tsav files
              'start_statef': the checkpoint to resume from ('' for a fresh run)
              'chkpt_start', 'chkpt_intv', 'chkpt_stop': interval checkpointing,
                              off when chkpt_intv is 0
              'state_format': 'roe1', 'roe3' or 'pkl' (see STATE_FORMATS)
            The derived defaults are the reference's: a tsav that is not given is
            one time step before tend, and its tsav_ext is the save time printed
            with one decimal (tsav_label). The file name itself is made where the
            state is saved, because the reference takes the tsav_ext of the save
            time nearest to the step that saves.
        """
        tend  = self.value('tend')
        dt_ms = self.value('dt') * DT_MICROSECONDS_TO_MS
        nsav  = self.count('tsav')
        if nsav > MAX_SAVE_TIMES:
            raise ValueError('num_tsav = {}: at most {} save times are accepted'.format(
                nsav, MAX_SAVE_TIMES))
        saves : list = []
        for index in range(nsav):
            tsav = self.value('tsav[{}]'.format(index))
            if tsav is None:
                tsav = tend - dt_ms
            if tsav < 0.0:
                raise ValueError('tsav[{}] = {}: a save time cannot be negative'.format(index, tsav))
            suffix = self.value('tsav_ext[{}]'.format(index))
            if suffix is None or len(suffix.strip()) == 0:
                suffix = tsav_label(tsav)
            saves.append((tsav, suffix.strip()))
        chkpt_start = self.value('chkpt_start')
        chkpt_intv  = self.value('chkpt_intv')
        chkpt_stop  = self.value('chkpt_stop')
        if chkpt_stop is None:
            chkpt_stop = tend
        for key, val in (('chkpt_start', chkpt_start), ('chkpt_intv', chkpt_intv),
                         ('chkpt_stop', chkpt_stop)):
            if val < 0.0 or val > tend:
                raise ValueError('{} = {}: must lie between 0 and tend = {}'.format(key, val, tend))
        state_format = self.value('state_format').strip()
        if state_format not in STATE_FORMATS:
            raise ValueError('state_format = "{}": must be one of {}'.format(
                state_format, ', '.join(STATE_FORMATS)))
        return({'save_times': saves,
                'write_statef': self.value('write_statef'),
                'state_format': state_format,
                'start_statef': self.value('start_statef').strip(),
                'chkpt_start': chkpt_start,
                'chkpt_intv': chkpt_intv,
                'chkpt_stop': chkpt_stop})

    def region_tags(self, prefix: str, index: int) -> list:
        """ region_tags(prefix, index) returns the element tags claimed by one
            entry. An empty list means the entry claims nothing.
            That is not the same as governing nothing: entry 0 is the default
            region and governs every tag no other entry claims, whether it
            lists IDs or not (see tag_to_entry).
            Both spellings are accepted: the aggregate `ID = 1:3,7` and the
            indexed `ID[0] = 1` with its num_IDs counter.
            A slot inside the count that the file never assigns holds
            UNSET_REGION_ID and is reported and dropped, as the reference
            reports it ("not all %u IDs provided"). It must not survive as a
            tag: on the nodal path the same value is the ID of a node no region
            reaches, so an entry claiming it would take over the whole default
            region. Nothing legitimate is lost, because an element tag that
            reaches the nodal assignment is never negative (point_region_ids
            refuses the mesh outright).
        """
        aggregate = self.__store.get('{}[{}].ID'.format(prefix, index))
        if aggregate is not None:
            tags = expand_idset(aggregate)
        else:
            tags = [self.value('{}[{}].ID[{}]'.format(prefix, index, jid))
                    for jid in range(self.__id_count(prefix, index))]
        if UNSET_REGION_ID in tags:
            self.__note_once('{}[{}] claims {} ID(s) but not all of them are given: the '
                             'missing one(s) claim no tag'.format(prefix, index, len(tags)))
            tags = [tag for tag in tags if tag != UNSET_REGION_ID]
        return(tags)

    def tag_to_entry(self, prefix: str, tags: set) -> dict:
        """ tag_to_entry(prefix, tags) maps each tag to the index of the entry
            that governs it, as the reference's region_mask() does:
              * entry 0 is the implicit default. It claims nothing of its own,
                and the IDs it may list do not compete, because the reference
                builds the tag-to-region map over the entries 1..n only
                (physics/ionics.cc:415, and the comment at line 355, "region 0
                is the implicit default").
              * an entry from 1 onwards claims exactly the tags it lists;
              * a tag two entries claim goes to the one with the HIGHER index,
                which is where the reference's map ends up after it has walked
                the entries in order;
              * every other tag belongs to entry 0, the value the reference
                initialises its whole region array with (ionics.cc:410). Such a
                tag therefore takes entry 0's parameters, not the library
                defaults: there is always a default region.
            Three things are reported and otherwise left alone, the same three
            the reference warns about: a tag an entry claims but the mesh does
            not carry, a tag claimed twice, and the tags that fall to entry 0.
        """
        if self.count(prefix) == 0:
            # the file mentions no entry of this family at all, so there is no
            # default region to fall back on and the caller uses the documented
            # defaults. The reference always has one entry (num_gregions and
            # num_imp_regions both default to 1), so it has no such case.
            return({})
        assignment : dict = {tag: 0 for tag in tags}
        claimed : dict    = {}
        for index in range(self.count(prefix)):
            for tag in self.region_tags(prefix, index):
                if tag not in tags:
                    self.__note_once('region tag {} in {}[{}] is not in the '
                                     'element list'.format(tag, prefix, index))
                    continue
                if index == 0:
                    # listed on the default entry, which does not compete: the
                    # tag is entry 0's anyway unless another entry claims it
                    continue
                if tag in claimed:
                    self.__note_once('region tag {} is claimed by both {}[{}] and {}[{}]: the '
                                     'entry with the higher index governs it'.format(
                                         tag, prefix, claimed[tag], prefix, index))
                claimed[tag] = index
                assignment[tag] = index
        if self.count(prefix) > 1:
            # with a single entry every tag is the default one's by definition,
            # and the reference does not build the map at all, so it says
            # nothing either. NODAL_DEFAULT_TAG is not a mesh tag and is left
            # out: on the nodal path it stands for the nodes no region reaches.
            defaulted = sorted(tag for tag, owner in assignment.items()
                               if owner == 0 and tag != NODAL_DEFAULT_TAG)
            if len(defaulted) > 0:
                self.__note_once('tag(s) {} are claimed by no {} other than the default one: '
                                 'they take {}[0]'.format(
                                     ', '.join(str(tag) for tag in defaulted), prefix, prefix))
        return(assignment)

    def element_property_maps(self, tags: set) -> dict:
        """ element_property_maps(tags) returns the {tag: value} maps of the
            element properties of the diffusion problem: sigma_l, sigma_t (both
            already in um^2/ms, undivided) and beta. The solver divides the
            conductivity by reference_beta() alone and carries beta/beta_ref on
            the mass integral.
        """
        sigma_l : dict = {}
        sigma_t : dict = {}
        beta : dict    = {}
        gassign = self.tag_to_entry('gregion', tags)
        iassign = self.tag_to_entry('imp_region', tags)
        equivalent = self.value('bidm_eqv_mono') != 0
        for tag in tags:
            gindex = gassign.get(tag)
            if gindex is None:
                g_il, g_it = REGISTRY['gregion[].g_il'][1], REGISTRY['gregion[].g_it'][1]
                g_el, g_et = REGISTRY['gregion[].g_el'][1], REGISTRY['gregion[].g_et'][1]
                g_mult     = REGISTRY['gregion[].g_mult'][1]
            else:
                g_il   = self.value('gregion[{}].g_il'.format(gindex))
                g_it   = self.value('gregion[{}].g_it'.format(gindex))
                g_el   = self.value('gregion[{}].g_el'.format(gindex))
                g_et   = self.value('gregion[{}].g_et'.format(gindex))
                g_mult = self.value('gregion[{}].g_mult'.format(gindex))
            if equivalent:
                # the bidomain-equivalent monodomain conductivity is the
                # half harmonic mean of the two domains, eigenvalue by eigenvalue
                g_il = self.__parallel(g_il, g_el)
                g_it = self.__parallel(g_it, g_et)
            sigma_l[tag] = CONDUCTIVITY_TO_UM2_PER_MS * g_mult * g_il
            sigma_t[tag] = CONDUCTIVITY_TO_UM2_PER_MS * g_mult * g_it
            iindex = iassign.get(tag)
            if iindex is None:
                beta[tag] = (REGISTRY['imp_region[].cellSurfVolRatio'][1]
                             * REGISTRY['imp_region[].volFrac'][1])
            else:
                beta[tag] = (self.value('imp_region[{}].cellSurfVolRatio'.format(iindex))
                             * self.value('imp_region[{}].volFrac'.format(iindex)))
            if beta[tag] <= 0.0:
                raise ValueError('imp_region[{}]: cellSurfVolRatio * volFrac must be '
                                 'positive, got {}'.format(iindex, beta[tag]))
        return({'sigma_l': sigma_l, 'sigma_t': sigma_t, 'beta': beta})

    def reference_beta(self, beta_map: dict) -> float:
        """ reference_beta(beta_map) returns the single value of beta that the
            conductivity is divided by, given the per-tag beta map that
            element_property_maps() built.
            The equation may be divided by a constant but not by a function of
            space, so one value leaves the membrane side and the rest of beta
            stays there as the coefficient beta/beta_ref of the mass integral
            (see gpuSolve.physics.diffusion_tensor). Which value is a free
            choice: scaling both matrices by a constant does not change the
            solution. Two things decide it:
              * the beta of imp_region[0] when it governs a tag of this mesh.
                It is the default region, so that is the value this front end
                has always divided by, and a file with one beta then assembles
                exactly the matrices it did before beta moved;
              * otherwise the smallest beta in the map, because imp_region[0]'s
                own value then belongs to no element: dividing by it would
                rescale a system that should not have moved. This happens when
                the other regions claim every tag of the mesh between them.
            The reference is taken FROM THE MAP rather than computed beside it,
            so that the divisor and the weights cannot disagree.
        """
        if len(beta_map) == 0:
            raise ValueError('reference_beta: the beta map is empty, so there is no mesh '
                             'tag to take a reference from')
        values = set(float(value) for value in beta_map.values())
        default = None
        if self.count('imp_region') > 0:
            default = float(self.value('imp_region[0].cellSurfVolRatio')
                            * self.value('imp_region[0].volFrac'))
        beta_ref = default if default in values else min(values)
        if beta_ref <= 0.0:
            raise ValueError('cellSurfVolRatio * volFrac must be positive, got {}'.format(
                beta_ref))
        return(beta_ref)

    def ionic_model_name(self) -> str:
        """ ionic_model_name() returns the cell model named by the imp_regions,
            or '' when none is named and the run is pure diffusion
        """
        names = set()
        for index in range(self.count('imp_region')):
            name = self.value('imp_region[{}].im'.format(index)).strip()
            if len(name) > 0:
                names.add(name)
        if len(names) == 0:
            return('')
        if len(names) > 1:
            raise ValueError('this front end solves one cell model at a time, but the '
                             'imp_regions name {}'.format(', '.join(sorted(names))))
        return(names.pop())

    def ionic_model_class(self):
        """ ionic_model_class() returns the gpuSolve class for the named model;
            None for a pure diffusion run. `MitchellSchaeffer` selects the
            modified variant as soon as any region gives it a non-zero a_crit,
            which is exactly what that parameter means.
        """
        name = canonical_model_name(self.ionic_model_name())
        if len(name) == 0:
            return(None)
        if name not in IONIC_MODELS:
            raise ValueError('unknown cell model "{}"; this front end provides {}, and '
                             'accepts {}'.format(
                                 name, ', '.join(sorted(IONIC_MODELS.keys())),
                                 ', '.join('{} as {}'.format(alias, target) for alias, target
                                           in sorted(IONIC_MODEL_ALIASES.items()))))
        if IONIC_MODELS[name] is not None:
            return(IONIC_MODELS[name])
        modified = False
        for index in range(self.count('imp_region')):
            params = parse_im_param(self.value('imp_region[{}].im_param'.format(index)))
            if 'u_crit' in params:
                # no model exists yet, so a modifier has nothing to modify. It is
                # resolved against the modified variant's own default, because
                # the plain one has no u_crit at all: naming the parameter only
                # makes sense against the model that owns it.
                reference = float(ModifiedMS2v().get_parameter('u_crit'))
                if apply_param_mod(reference, params['u_crit']) != 0.0:
                    modified = True
        return(ModifiedMS2v if modified else MitchellSchaeffer2v)

    def ionic_model_options(self) -> dict:
        """ ionic_model_options() returns the extra constructor arguments of the
            cell model, as {argument: value}: today only {'cell_type': <TYPE>}
            when the model has cell types (IONIC_CELL_TYPES). The type comes
            from the `flags=<TYPE>` item of im_param; a region with no flags
            item asks for the model default, as it would in the reference.
            When every region asks for the same type, that type is the
            constructor default; when they differ, the constructor gets the
            model default (it then only governs tags no region claims) and the
            per-region types reach the model node by node through
            ionic_parameter_maps.
        """
        types, requested = self.__region_cell_types()
        if types is None:
            return({})
        name = canonical_model_name(self.ionic_model_name())
        distinct = set(requested.values())
        if len(distinct) == 1:
            return({'cell_type': distinct.pop()})
        return({'cell_type': DEFAULT_CELL_TYPE[name]})

    def imp_region_assignment(self, tags: set) -> dict:
        """ imp_region_assignment(tags) returns {node region ID: imp_region
            index} for the IDs point_region_ids() can put on a node of a mesh
            carrying the element tags `tags` (NODAL_DEFAULT_TAG included). It is
            the region every per-node quantity is resolved with: the cell
            parameters, the state files, and the region mask of a binary state
            file, which the reference writes as this index.
        """
        return(self.__nodal_tag_to_entry(tags)[1])

    def intracellular_region(self) -> tuple:
        """ intracellular_region() returns (defined, tags): how the parameters
            say which elements are myocardium, the reference's rule
            (simulator/sim_utils.cc, the submesh extraction):
              * no phys_region at all: (False, None). The reference then makes
                one intracellular region from the elements with a fibre
                direction; this front end keeps its own behaviour, which
                predates the physics regions, so that a parameter file without
                them runs exactly as it did;
              * intracellular regions with IDs: (True, the union of their
                tags). Every intracellular region adds its IDs to one tag set
                of the one intracellular mesh, so a region without IDs adds
                nothing to it;
              * intracellular regions none of which lists an ID: (True, None),
                the elements with a fibre direction, as in the first case (the
                reference extracts by fibres only when the tag set is empty).
            An extracellular region is noted and ignored (it needs a bidomain
            run); any other physics type, and parameters with physics regions
            but none intracellular, are refused.
        """
        count = self.count('phys_region')
        if count == 0:
            return((False, None))
        tags : set = set()
        found      = False
        for index in range(count):
            ptype = self.value('phys_region[{}].ptype'.format(index))
            name  = self.value('phys_region[{}].name'.format(index))
            if ptype == PHYSREG_INTRA_ELEC:
                found = True
                tags |= set(int(tag) for tag in self.region_tags('phys_region', index))
            elif ptype == PHYSREG_MECHANICS and self.value('mechDT') > 0.0:
                # the solid, solved by MechanicsRunner
                continue
            elif ptype == PHYSREG_EXTRA_ELEC:
                self.__note_once('phys_region[{}] ("{}") is an extracellular region: it is ignored, '
                                 'because it needs a bidomain run and gpuSolve solves the '
                                 'monodomain equation only'.format(index, name))
            elif ptype in PHYSICS_REGION_TYPES:
                raise ValueError('phys_region[{}].ptype = {} ({}) is not provided by gpuSolve, '
                                 'which solves intracellular electrics only'.format(
                                     index, ptype, PHYSICS_REGION_TYPES[ptype]))
            else:
                raise ValueError('phys_region[{}].ptype = {} is not a physics type (known: {})'.format(
                    index, ptype, ', '.join('{} {}'.format(key, value) for key, value
                                            in sorted(PHYSICS_REGION_TYPES.items()))))
        if not found:
            raise ValueError('num_phys_regions = {} but no phys_region is intracellular '
                             '(ptype = 0): there is no myocardium to solve on'.format(count))
        return((True, None if len(tags) == 0 else tags))

    def nodal_region_tags(self) -> set:
        """ nodal_region_tags() returns the element tags claimed by the
            imp_regions that take part in the nodal region assignment, i.e.
            imp_region[1] onwards.
            imp_region[0] is left out on purpose: it is the default region, and
            the reference builds its nodal mask over the regions 1..n only, so
            IDs written on region 0 do not compete for a node there either.
            An empty set therefore means that no tag competes, which is the
            assignment the reference makes when a single region is defined.
        """
        tags : set = set()
        for index in range(1, self.count('imp_region')):
            tags |= set(int(tag) for tag in self.region_tags('imp_region', index))
        return(tags)

    def __nodal_tag_to_entry(self, tags: set) -> tuple:
        """ (tags, assignment) for everything that is resolved node by node
            rather than element by element: the cell parameters, the plugin
            parameters and the state files.
            The node tags are the mesh tags plus NODAL_DEFAULT_TAG, the ID
            Triangulation.point_region_ids() gives a node that no region
            reaches. No region claims it, so tag_to_entry() gives it
            imp_region[0] by the one rule that also sends every unclaimed mesh
            tag there.
            This is the only place that resolves the nodal map. A consumer that
            pinned the sentinel itself could pin it differently, and the state
            files and the cell parameters once did exactly that: keep the
            resolution here and add consumers to it, rather than beside it.
        """
        nodal_tags = set(tags) | {NODAL_DEFAULT_TAG}
        return(nodal_tags, self.tag_to_entry('imp_region', nodal_tags))

    def ionic_parameter_maps(self, model, tags: set) -> dict:
        """ ionic_parameter_maps(model, tags) returns {parameter: {tag: value}}
            for every cell parameter that some im_param names. A tag whose
            region does not mention a parameter keeps the model's own default,
            so a parameter file and a hand-written script agree wherever the
            file is silent.
            For a model with cell types, when the regions ask for different
            types, the map starts with CELL_TYPE_PARAMETER (the numeric type of
            each tag; it comes first because setting it resets the type-
            dependent parameters), and every other parameter is resolved
            against the default of the tag's own cell type: flags first, then
            modifiers, as in the reference. Tags no region claims take the
            constructor type (ionic_model_options).
        """
        tags, assignment = self.__nodal_tag_to_entry(tags)
        per_region : dict = {}
        named : set       = set()
        for index in range(self.count('imp_region')):
            per_region[index] = parse_im_param(self.value('imp_region[{}].im_param'.format(index)))
            named |= set(per_region[index].keys())
        maps : dict = {}
        tag_types = self.__tag_cell_types(assignment, tags)
        # the cell model itself, also when plugins wrap it
        cell_model = model.model() if hasattr(model, 'plugin_names') else model
        if tag_types is not None and len(set(tag_types.values())) > 1:
            maps[CELL_TYPE_PARAMETER] = {tag: cell_model.cell_type_default(CELL_TYPE_PARAMETER, ctype)
                                         for tag, ctype in tag_types.items()}
        for pname in sorted(named):
            reference = model.get_parameter(pname)
            if reference is None:
                raise ValueError('cell model {} has no parameter "{}"'.format(
                    model.model_name(), pname))
            maps[pname] = {}
            for tag in tags:
                if tag_types is None:
                    fallback = float(reference)
                else:
                    fallback = cell_model.cell_type_default(pname, tag_types[tag])
                index = assignment.get(tag)
                modifier = per_region.get(index, {}).get(pname)
                if modifier is None:
                    maps[pname][tag] = fallback
                else:
                    maps[pname][tag] = apply_param_mod(fallback, modifier)
        return(maps)

    def __region_cell_types(self) -> tuple:
        """ (types, {imp_region index: type}) for the regions that name a cell
            model; types is None, and the dict empty, for a model without cell
            types. Validates the flags items.
        """
        # the tables are keyed by the canonical name, while the messages keep
        # the name the input used: a reader looking for "Tomek19" in the error
        # must find the word they wrote
        name  = self.ionic_model_name()
        types = IONIC_CELL_TYPES.get(canonical_model_name(name))
        requested : dict = {}
        for index in range(self.count('imp_region')):
            if len(self.value('imp_region[{}].im'.format(index)).strip()) == 0:
                continue
            flag = im_flags(self.value('imp_region[{}].im_param'.format(index)))
            if types is None:
                if len(flag) > 0:
                    raise ValueError('imp_region[{}].im_param: flags={} is given, but cell model '
                                     '{} has no cell types in this front end'.format(
                                         index, flag, name))
                continue
            if len(flag) == 0:
                flag = DEFAULT_CELL_TYPE[canonical_model_name(name)]
            if flag not in types:
                # a "|"-separated list lands here too: a node has exactly one
                # cell type, so a combination has no meaning
                raise ValueError('imp_region[{}].im_param: flags={} is not a cell type of {}; '
                                 'use one of {}'.format(index, flag, name, ', '.join(types)))
            requested[index] = flag
        return((types, requested))

    def __tag_cell_types(self, assignment: dict, tags: set) -> dict:
        """ {tag: cell type} for a model with cell types, None otherwise. A tag
            no region claims takes the constructor type.
        """
        types, requested = self.__region_cell_types()
        if types is None:
            return(None)
        default = self.ionic_model_options()['cell_type']
        return({tag: requested.get(assignment.get(tag), default) for tag in tags})

    def region_plugins(self, index: int) -> list:
        """ region_plugins(index) returns the plugin names imp_region[index].plugins
            lists, in order. An unknown name and a name listed twice are errors:
            the reference accepts a repeated plugin but tunes only its first
            copy, so two copies cannot differ there and the file is refused
            rather than read differently.
        """
        text  = self.value('imp_region[{}].plugins'.format(index))
        names = [name.strip() for name in text.split(PLUGIN_LIST_SEPARATOR) if len(name.strip()) > 0]
        for name in names:
            if name not in IONIC_PLUGINS and name not in TENSION_PLUGINS:
                raise ValueError('imp_region[{}].plugins: unknown plugin "{}"; this front end '
                                 'provides {}'.format(index, name,
                                                      ', '.join(sorted(list(IONIC_PLUGINS.keys())
                                                                       + list(TENSION_PLUGINS.keys())))))
        repeated = sorted(set(name for name in names if names.count(name) > 1))
        if len(repeated) > 0:
            raise ValueError('imp_region[{}].plugins lists {} more than once. The reference '
                             'simulator accepts this but applies every plug_param entry to the '
                             'first copy and leaves the others at their defaults, so the copies '
                             'cannot be tuned apart; list each plugin once and scale its '
                             'parameters instead'.format(index, ', '.join(repeated)))
        return(names)

    def state_init_files(self, tags: set) -> list:
        """ state_init_files(tags) returns the single-cell state files that
            imp_region[].im_sv_init names, one entry per region that names one:
              'index':   the index of the imp_region
              'name':    the name of the region, for the messages
              'file':    the state file
              'tags':    the node region IDs the region governs, sorted
              'plugins': the plugin names the region lists, in order
            The IDs are the ones point_region_ids() puts on a node, resolved
            through the nodal map, so imp_region[0] carries NODAL_DEFAULT_TAG
            and its file reaches every node the other regions do not claim, as
            the reference's region 0 does. Matching on the declared IDs alone
            would drop that file and leave the bulk of the mesh on the cell
            model's own defaults.
            A region whose file is empty, and one that governs no ID, are left
            out; the second is noted, because a file that reaches no node is
            almost always a mistake in the tag list.
        """
        _nodal_tags, assignment = self.__nodal_tag_to_entry(tags)
        entries : list = []
        for index in range(self.count('imp_region')):
            fname = self.value('imp_region[{}].im_sv_init'.format(index)).strip()
            if len(fname) == 0:
                continue
            claimed = sorted(tag for tag, owner in assignment.items() if owner == index)
            if len(claimed) == 0:
                self.add_note('imp_region[{}].im_sv_init = "{}" is ignored: the region governs no '
                              'element tag of this mesh'.format(index, fname))
                continue
            entries.append({'index':   index,
                            'name':    self.value('imp_region[{}].name'.format(index)),
                            'file':    fname,
                            'tags':    claimed,
                            'plugins': self.region_plugins(index)})
        return(entries)

    def ionic_plugin_classes(self) -> list:
        """ ionic_plugin_classes() returns the plugin classes of the run: every
            plugin that some imp_region lists, once, in the order they are first
            listed. A plugin can then be switched on in some regions only (see
            plugin_parameter_maps). Plugins need a cell model to attach to.
        """
        classes : list = []
        for index in range(self.count('imp_region')):
            for name in self.region_plugins(index):
                # a tension is not a current: MechanicsRunner reads it
                if name in TENSION_PLUGINS:
                    continue
                if IONIC_PLUGINS[name] not in classes:
                    classes.append(IONIC_PLUGINS[name])
        if len(classes) > 0 and len(self.ionic_model_name()) == 0:
            raise ValueError('imp_region[].plugins names a plugin but no imp_region names a cell '
                             'model (imp_region[].im): a plugin adds a current to a cell model '
                             'and cannot run on its own')
        return(classes)

    def plugin_parameter_maps(self, model, tags: set) -> dict:
        """ plugin_parameter_maps(model, tags) returns {parameter: {tag: value}}
            for the plugins of an IonicModelWithPlugins, with the parameters
            named '<plugin class>.<name>':
              * '<plugin class>.active', 1 on the tags of the regions that list
                the plugin and 0 elsewhere (omitted when it is 1 everywhere);
              * every parameter that some plug_param mentions. Entry i of a
                region's plug_param (':'-separated) tunes plugin i of that
                region's plugins list; a tag whose region does not mention the
                parameter keeps the plugin default.
        """
        tags, assignment = self.__nodal_tag_to_entry(tags)
        per_region : dict = {}
        for index in range(self.count('imp_region')):
            names = self.region_plugins(index)
            text  = self.value('imp_region[{}].plug_param'.format(index)).strip()
            lists = text.split(PLUGIN_LIST_SEPARATOR) if len(text) > 0 else []
            if len(lists) > len(names):
                raise ValueError('imp_region[{}].plug_param has {} entries but plugins lists {} '
                                 'plugin{}; entry i tunes plugin i'.format(
                                     index, len(lists), len(names), '' if len(names) == 1 else 's'))
            per_region[index] = {}
            for iplug, name in enumerate(names):
                if name in TENSION_PLUGINS:
                    continue
                text_i = lists[iplug] if iplug < len(lists) else ''
                per_region[index][IONIC_PLUGINS[name].__name__] = parse_im_param(text_i, {})
        maps : dict = {}
        for classname in model.plugin_names():
            active = {}
            for tag in tags:
                index = assignment.get(tag)
                active[tag] = 1.0 if classname in per_region.get(index, {}) else 0.0
            if any(value != 1.0 for value in active.values()):
                maps['{}{}{}'.format(classname, PLUGIN_SEPARATOR, ACTIVE_PARAMETER)] = active
            named : set = set()
            for params in per_region.values():
                named |= set(params.get(classname, {}).keys())
            for pname in sorted(named):
                full = '{}{}{}'.format(classname, PLUGIN_SEPARATOR, pname)
                reference = model.get_parameter(full)
                if reference is None or pname == ACTIVE_PARAMETER:
                    raise ValueError('plugin {} has no parameter "{}"'.format(classname, pname))
                fallback = float(reference)
                maps[full] = {}
                for tag in tags:
                    modifier = per_region.get(assignment.get(tag), {}).get(classname, {}).get(pname)
                    if modifier is None:
                        maps[full][tag] = fallback
                    else:
                        maps[full][tag] = apply_param_mod(fallback, modifier)
        return(maps)

    def stimuli(self) -> list:
        """ stimuli() returns one (props, geometry) pair per stimulus: the dict
            Stimulus is built from, and how the stimulated nodes are selected.

            The electrode is described either by a vertex file, as
            {'vtx_file': name}, or geometrically by the corners of a box in
            micrometres, as {'p0': [...], 'p1': [...]}. A vertex file names the
            nodes outright and therefore wins over a box, which is what a
            non-empty vtx_file means in this format.
        """
        stims : list = []
        tend = self.value('tend')
        legacy = self.__uses_legacy_stimuli()
        # both families share num_stim; without it, each infers its own size
        for index in range(self.count('stimulus' if legacy else 'stim')):
            if legacy:
                entry = self.__legacy_stimulus(index)
            else:
                entry = {member: self.value('stim[{}].{}'.format(index, member))
                         for member in LEGACY_STIM_KEYS.values()}
                entry['elec.p0'] = [self.value('stim[{}].elec.p0[{}]'.format(index, k)) for k in range(3)]
                entry['elec.p1'] = [self.value('stim[{}].elec.p1[{}]'.format(index, k)) for k in range(3)]
            ctype = entry['crct.type']
            if ctype != 0:
                raise ValueError('stim[{}].crct.type = {}: this front end applies transmembrane '
                                 'stimuli (type 0) only, and silently treating an intra- or '
                                 'extracellular electrode as one would change the '
                                 'physics'.format(index, ctype))
            start    = entry['ptcl.start']
            duration = entry['ptcl.duration']
            npls     = entry['ptcl.npls']
            bcl      = entry['ptcl.bcl']
            name     = entry['name']
            # the derived defaults of the reference: a protocol that says
            # nothing is one pulse covering the rest of the simulation
            if duration is None:
                duration = tend - start
            if npls is None:
                npls = 1 if tend > 0.0 else 0
            if bcl is None:
                bcl = tend - start
            if legacy:
                shape = LEGACY_PULSE_SHAPE
            else:
                wform = self.value('stim[{}].pulse.shape'.format(index))
                if wform not in PULSE_SHAPES:
                    raise ValueError('stim[{}].pulse.shape = {}: this front end samples the '
                                     'square (0) and truncated exponential (1) pulses only, '
                                     'and the shape changes the charge the stimulus '
                                     'delivers'.format(index, wform))
                shape = PULSE_SHAPES[wform]
            props = {'tstart': start,
                     'nstim': npls,
                     'period': bcl if bcl > 0.0 else 1.0,
                     'duration': duration,
                     'intensity': entry['pulse.strength'],
                     'shape': shape,
                     'tau_edge': entry['pulse.tau_edge'],
                     'tau_plateau': entry['pulse.tau_plateau'],
                     'd1': entry['pulse.d1'],
                     'bias': entry['pulse.bias'],
                     'name': name if len(name) > 0 else '{}{}'.format(DEFAULT_STIM_NAME, index)}
            p0 = entry['elec.p0']
            p1 = entry['elec.p1']
            vtx_file = entry['elec.vtx_file'].strip()
            if len(vtx_file) > 0:
                if any(corner != 0.0 for corner in p0 + p1):
                    self.__notes.append('stim[{}] names both a vertex file and a box: the '
                                        'vertex file defines the electrode'.format(index))
                stims.append((props, {'vtx_file': vtx_file}))
            else:
                stims.append((props, {'p0': p0, 'p1': p1}))
        return(stims)

    def lat_detectors(self) -> list:
        """ lat_detectors() returns one config dict per local activation time
            detector asked for by num_LATs / lats[], ready to build a
            LatDetector from: 'method', 'threshold', 'mode', 'all', 'start'
            and 'ID'. The caller adds 'dt', the solver step, which the
            sub-step interpolation of an activation time needs.

            Two kinds of entry are dropped rather than run, each with a note,
            which is what the reference does with them as well:
              * measurand = 1 (Phie). The extracellular potential needs the
                elliptic (bidomain) solve this monodomain front end does not
                perform, and the reference likewise ignores a Phie detector
                when bidomain is off. Measuring Vm instead would silently
                write a file holding a different quantity than the input asked
                for, so the detector is skipped and no file is written.
              * method <= 0, the reference's own switch for a disabled entry.
            A method above 2 is an error: it names no detection rule, and
            running it as one of the two would be a guess.
        """
        detectors : list = []
        for index in range(self.count('lats')):
            measurand = self.value('lats[{}].measurand'.format(index))
            method    = self.value('lats[{}].method'.format(index))
            if measurand != 0:
                self.__notes.append('lats[{}].measurand = {} asks for Phie: this front end '
                                    'solves the monodomain equation and has no extracellular '
                                    'potential, so lats[{}] is ignored and no activation file '
                                    'is written'.format(index, measurand, index))
                continue
            if method <= 0:
                self.__notes.append('lats[{}].method = {}: the entry is disabled, so no '
                                    'activation file is written'.format(index, method))
                continue
            if method > 2:
                raise ValueError('lats[{}].method = {}: the methods are 1 (instant of '
                                 'threshold crossing) and 2 (instant of maximum '
                                 'derivative)'.format(index, method))
            all_flag = self.value('lats[{}].all'.format(index))
            if all_flag not in (0, 1):
                raise ValueError('lats[{}].all = {}: 1 records every activation, 0 only the '
                                 'first of each node'.format(index, all_flag))
            start = self.value('lats[{}].start'.format(index))
            if start < 0.0:
                raise ValueError('lats[{}].start = {}: a recording start cannot be '
                                 'negative'.format(index, start))
            mode = self.value('lats[{}].mode'.format(index))
            if mode not in (0, 1):
                raise ValueError('lats[{}].mode = {}: 0 selects the upstroke (+slope crossing '
                                 'or maximum derivative), 1 the downstroke'.format(index, mode))
            name = self.value('lats[{}].ID'.format(index)).strip()
            if len(name) == 0:
                # the format derives the default name from LAT_ID[measurand];
                # measurand is Vm here, so index 0 of that array
                lat_id = self.value('LAT_ID[0]')
                name   = DEFAULT_LAT_ID if lat_id is None else lat_id.strip()
            detectors.append({'method': method,
                              'threshold': self.value('lats[{}].threshold'.format(index)),
                              'mode': mode,
                              'all': all_flag,
                              'start': start,
                              'ID': name})
        return(detectors)

    # ---- internals ----------------------------------------------------------
    def __uses_legacy_stimuli(self) -> bool:
        """ whether the stimuli are written with the legacy stimulus[] keys.
            Both families share num_stim and their indices. The reference picks
            ONE family for the whole run, and when both are set it keeps stim[]
            and drops every stimulus[] entry with only a warning
            (simulator/sim_utils.cc, the legacy_stim_set / new_stim_set test).
            A file that mixes them is refused here instead: silently dropping
            the stimuli someone wrote is the kind of change a run must not hide.
        """
        legacy = any(key.startswith('stimulus[') for key in self.__store)
        modern = any(key.startswith('stim[') for key in self.__store)
        if legacy and modern:
            raise ValueError('both stim[] and the legacy stimulus[] keys are set. The reference '
                             'would use stim[] only and drop every stimulus[] entry; write all '
                             'the stimuli with one of the two families')
        return(legacy)

    def __legacy_stimulus(self, index: int) -> dict:
        """ translates stimulus[index] onto the stim[] members, keyed as in
            LEGACY_STIM_KEYS plus 'elec.p0' and 'elec.p1'. The box follows the
            reference translation (physics/stimulate.cc, stimulus::translate):
            p0 = x0 - (ctr_def ? xd/2 : 0), p1 = p0 + xd, and the same in y, z,
            so ctr_def makes (x0, y0, z0) the centre of the box rather than its
            corner.
        """
        entry : dict = {}
        for legacy, member in LEGACY_STIM_KEYS.items():
            entry[member] = self.value('stimulus[{}].{}'.format(index, legacy))
        centred = self.value('stimulus[{}].ctr_def'.format(index)) != 0
        p0 : list = []
        p1 : list = []
        for axis in ('x', 'y', 'z'):
            origin = self.value('stimulus[{}].{}0'.format(index, axis))
            extent = self.value('stimulus[{}].{}d'.format(index, axis))
            corner = origin - (0.5 * extent if centred else 0.0)
            p0.append(corner)
            p1.append(corner + extent)
        entry['elec.p0'] = p0
        entry['elec.p1'] = p1
        return(entry)

    def __parallel(self, g_intra: float, g_extra: float) -> float:
        """ half the harmonic mean of the two domain conductivities """
        total = g_intra + g_extra
        if total <= 0.0:
            return(0.0)
        return((g_intra * g_extra) / total)

    def __cast(self, raw: str, vtype: str, key: str):
        """ turns the text of an assignment into the type the registry declares """
        try:
            if vtype == 'int':
                # "1" and "1.0" both name the integer 1
                return(int(float(raw)))
            if vtype == 'float':
                return(float(raw))
            if vtype == 'idset':
                return(expand_idset(raw))
            return(raw)
        except ValueError:
            raise ValueError('{}: cannot read "{}" as {}'.format(key, raw, vtype))

    def __validate(self):
        """ every assigned key must be in the registry """
        unknown = sorted(k for k in self.__store if pattern_of(k) not in REGISTRY)
        if len(unknown) > 0:
            raise ValueError('Unrecognized keyword{}: {}'.format(
                '' if len(unknown) == 1 else 's', ', '.join(unknown)))

    def __id_count(self, prefix: str, index: int) -> int:
        """ how many ID slots one entry of an indexed family claims, in the
            indexed `ID[j]` spelling.
            It is the LARGER of the num_IDs counter and the highest slot the
            file assigns, which is what the reference's parser resolves a
            counter to (parser/runtime.cpp: the explicit counter is written
            first, then the count inferred from the assigned leaves raises it).
            So a counter that is too small does not silently drop a tag, and a
            counter that is too large leaves slots unset, which region_tags()
            reports and drops. Reading the assigned slots is not enough on its
            own: the file may leave a gap, and a gap inside the count is a
            missing ID rather than the end of the list.
        """
        declared = self.value('{}[{}].num_IDs'.format(prefix, index))
        head     = '{}[{}].ID['.format(prefix, index)
        assigned = -1
        for key in self.__store:
            if key.startswith(head):
                assigned = max(assigned, indices_of(key)[-1])
        return(max(int(declared), 1 + assigned))

    def __note_once(self, note: str) -> None:
        """ __note_once(note) records a line for the run banner unless it is
            already there. The tag-to-entry map is resolved once per consumer
            (the element properties, the cell parameters, the plugin parameters,
            the state files), and the same tag list gives the same notes every
            time; the banner must not repeat them.
        """
        if note not in self.__notes:
            self.__notes.append(note)

    def __resolve_count(self, prefix: str) -> int:
        """ how many entries an indexed family has. The counter wins when it is
            given, because that is what it is for; an entry beyond it is an
            error rather than a silent omission. With no counter the count is
            inferred from the highest index that appears.
        """
        counter = ARRAY_COUNTERS[prefix]
        highest = -1
        head    = '{}['.format(prefix)
        for key in self.__store:
            if key.startswith(head):
                highest = max(highest, indices_of(key)[0])
        if counter in self.__store:
            declared = int(float(self.__store[counter]))
            if highest >= declared:
                raise ValueError('{} = {} but {}[{}] is assigned: raise the counter or '
                                 'drop the entry'.format(counter, declared, prefix, highest))
            return(declared)
        return(1 + highest)

    def __collect_notes(self):
        """ record every resolved value that asks for something gpuSolve does
            differently. Silence means the request and the implementation agree.
        """
        if self.value('bidomain') != 0:
            self.__notes.append('bidomain = {} {}: gpuSolve solves the monodomain equation '
                                'only'.format(self.value('bidomain'), self.__origin_of('bidomain')))
        if self.value('mass_lumping') != 0:
            self.__notes.append('mass_lumping = {} {}: gpuSolve assembles the consistent mass '
                                'matrix, i.e. it behaves as mass_lumping = 0'.format(
                                    self.value('mass_lumping'), self.__origin_of('mass_lumping')))
        if self.value('operator_splitting') == 0:
            self.__notes.append('operator_splitting = 0 {}: gpuSolve always splits the ionic '
                                'and the diffusion update'.format(
                                    self.__origin_of('operator_splitting')))
        if self.value('parab_solve') != PARAB_SOLVE_THETA:
            self.__notes.append('parab_solve = {} {}: only the theta method (1) is implemented; '
                                'the diffusion term is advanced with implicit Euler '
                                '(theta = 1)'.format(self.value('parab_solve'),
                                                     self.__origin_of('parab_solve')))
        elif not (THETA_REFERENCE_MIN <= self.value('theta') <= THETA_REFERENCE_MAX):
            self.__notes.append('theta = {} {}: outside the reference range [{}, {}]; accepted '
                                'here (1 is implicit Euler)'.format(
                                    self.value('theta'), self.__origin_of('theta'),
                                    THETA_REFERENCE_MIN, THETA_REFERENCE_MAX))
        for index in range(self.__count_or_zero('tsav')):
            tsav = self.value('tsav[{}]'.format(index))
            if tsav is not None and tsav > self.value('tend'):
                self.__notes.append('tsav[{}] = {} is after tend = {}: that state is never '
                                    'saved'.format(index, tsav, self.value('tend')))
        selected = self.ionic_model_name()
        if selected in IONIC_MODEL_ALIASES:
            # the substitution is never silent: a reader who wrote the fork's
            # name must be told which class ran, and that the parameters they
            # tune are the ones it carries
            target = IONIC_MODEL_ALIASES[selected]
            self.__notes.append('imp_region[].im = {} is provided by this library\'s {}: the '
                                'same state variables and the same exposed parameters, so a '
                                '{} state file is read and written as '
                                'one'.format(selected, target, selected))
        if self.__count_or_zero('lats') > 0 and len(self.value('start_statef').strip()) > 0:
            # the reference carries the activation files of the previous run
            # directory over and appends to them; here each segment writes its
            # own file, so a restart must be told that its file covers the
            # segment only
            self.__notes.append('restart with num_LATs = {}: the activation files hold the '
                                'activations of this segment only, not those already written '
                                'by the run that was checkpointed'.format(
                                    self.__count_or_zero('lats')))
        if self.value('prepacing_bcl') > 0.0:
            # every one of these leaves prepacing switched on but unable to do
            # anything, and the run then starts from the resting state without
            # a word unless it is said here
            if self.value('prepacing_beats') <= 0:
                self.__notes.append('prepacing_bcl = {} is set but prepacing_beats = {}: there '
                                    'is nothing to pace, so no prepacing is done'.format(
                                        self.value('prepacing_bcl'),
                                        self.value('prepacing_beats')))
            if len(self.value('prepacing_lats')) == 0:
                self.__notes.append('prepacing_bcl = {} is set but prepacing_lats names no '
                                    'file: the activation times say where each cell sits in '
                                    'the activation sequence, so no prepacing is done'.format(
                                        self.value('prepacing_bcl')))
        elif self.value('prepacing_beats') > 0:
            self.__notes.append('prepacing_beats = {} is set but prepacing_bcl = {}: prepacing '
                                'is switched on by a positive cycle length, so no prepacing is '
                                'done'.format(self.value('prepacing_beats'),
                                              self.value('prepacing_bcl')))
        if 'meshformat' in self.__store:
            self.__notes.append('meshformat = {} is accepted but not used: the mesh reader '
                                'does not take a format switch'.format(self.value('meshformat')))
        for index in range(self.__count_or_zero('gregion')):
            for member in ('g_in', 'g_en'):
                if 'gregion[{}].{}'.format(index, member) in self.__store:
                    self.__notes.append('gregion[{}].{} is set: the diffusion tensor is '
                                        'transversely isotropic, so the sheet-normal '
                                        'conductivity is not used'.format(index, member))

    def __origin_of(self, key: str) -> str:
        """ says whether a value was written down or inherited. A note about a
            key the user never typed is otherwise baffling: most of these fire
            on the default, not on anything the input asked for.
        """
        if key in self.__store:
            return('(set in the input)')
        return('(the default of this format; the input does not set it)')

    def __count_or_zero(self, prefix: str) -> int:
        """ the family size during note collection, before count() is safe """
        return(self.__counts.get(prefix, 0) if self.__counts is not None else 0)
