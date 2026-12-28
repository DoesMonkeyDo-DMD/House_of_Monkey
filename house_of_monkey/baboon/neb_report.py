"""neb.out and the step-by-step geometries of one CI-NEB and its TS search.

    neb.out                       tables of this CI-NEB
    ts-pos.xyz                    every step of the TS search
    details/image_00-pos.xyz      every step of image 0 (image_00-frc.xyz: forces)
    details/downhill_1-pos.xyz    from the TS down to the first side

PrintImageTRJ, PrintForces and PrintTSTRJ of %output choose the XYZ files; otherwise Print does.
"""

import numpy as np

from house_of_monkey.common.report import SILENT, Report, Steps
from house_of_monkey.common.xyz import Trajectory, local_extrema

from .molecules import BOHR, KJ

EV = 27.211386246


def own_file(folder, report):
    """The report of one CI-NEB, at the print level of the run."""
    if report is None or report.silent:
        return SILENT
    result = Report(folder/'neb.out')
    result.level, result.files = report.level, report.files
    return result


def write_result(folder, report, status, reason):
    """Last lines of neb.out: a converged band can still be rejected, or a run can stop early."""
    if reason:
        out = own_file(folder, report)
        out.write()
        out.text('RESULT', f'{status}: {reason}')


class BandLog:
    def __init__(self, folder, elements, options, report, solvent):
        self.folder, self.elements, self.options, self.solvent = folder, elements, options, solvent
        self.out = own_file(folder, report)
        self.images, self.save_forces = self.out.saves('print_image_trj','medium'), self.out.saves('print_forces','high')
        self.active = self.out.shows('medium') or self.images or self.save_forces
        self.table = self.last = self.positions = self.forces = None

    def start(self, images):
        if not self.active:
            return
        out, options = self.out, self.options
        details = self.folder/'details'
        if self.images or self.save_forces:
            details.mkdir(exist_ok=True)
        files = lambda kind: [Trajectory(details/f'image_{k:02d}-{kind}.xyz', self.elements) for k in range(images)]
        self.positions = files('pos') if self.images else None
        self.forces = files('frc') if self.save_forces else None
        if not out.shows('medium'):
            return
        out.section(f'CI-NEB {self.folder.name}')
        out.value('NEB', 'Method', 'GFN2-xTB')
        out.value('NEB', 'Medium', f'ALPB {self.solvent}' if self.solvent else 'gas')
        out.value('NEB', 'Images', images)
        out.value('NEB', 'Maximum steps', options['maxiter'])
        out.value('NEB', 'Climbing image starts below', options['tol_turn_on_ci'], 'Eh/bohr')
        out.write()
        out.text('NEB', 'Top = highest image above image 0 [kJ/mol]. Forces in Eh/bohr.')
        self.table = out.table('NEB', [('Step', '5d'), ('Phase', '>5s'), ('Img', '3d'), ('Top', '9.2f'), ('Max path', '10.6f'),
                                       ('RMS path', '10.6f'), ('Max CI', '10.6f'), ('RMS CI', '10.6f')])

    def step(self, number, band, metrics):
        energies = np.asarray(band.energies)
        self.last = metrics, band.climb
        for k, image in enumerate(band.images):
            if self.positions:
                self.positions[k].add(number, image.positions, energies[k]/EV)
            if self.forces:
                self.forces[k].add(number, image.get_forces(apply_constraint=False)*(BOHR/EV), energies[k]/EV)
        if self.table is None:
            return
        climbing = metrics[2:] if band.climb else (None, None)
        self.table.row(number, 'climb' if band.climb else 'relax', band.imax, (energies.max()-energies[0])*KJ/EV,
                       *metrics[:2], *climbing)

    def finish(self, converged, values):
        """values: (positions, kJ/mol) of the final images."""
        out, options = self.out, self.options
        if out.silent:
            return
        if self.last:
            (fmax, rms, cmax, crms), climb = self.last
            scale = options['tol_scale']
            out.write()
            out.write(f' NEB| {"Convergence check":<39}{"Value":>14}{"Limit":>14}{"OK":>7}')
            if climb:
                out.check('NEB', 'Climbing image, maximum', cmax, options['tol_maxf_ci'], 'Eh/bohr')
                out.check('NEB', 'Climbing image, RMS', crms, options['tol_rmsf_ci'], 'Eh/bohr')
            else:
                out.text('NEB', 'The climbing image did not start.')
            out.check('NEB', 'Path, maximum', fmax, scale*options['tol_maxf_ci'], 'Eh/bohr')
            out.check('NEB', 'Path, RMS', rms, scale*options['tol_rmsf_ci'], 'Eh/bohr')
        energies = np.array([e for _, e in values])
        relative, flags = energies-energies[0], local_extrema(energies)
        low, span = relative.min(), max(float(np.ptp(relative)), 1e-9)
        out.write()
        out.write(' NEB| Image     Energy [hartree]   Rel [kJ/mol]  Profile')
        for k, value in enumerate(relative):
            mark = 'X' if k == int(relative.argmax()) else 'o'
            note = ' max' if flags[k][0] else ' min' if flags[k][1] else ''
            out.write(f' NEB| {k:5d}{energies[k]/KJ:21.10f}{value:15.2f}  '+' '*round(24*(value-low)/span)+mark+note)
        out.value('NEB', 'Highest image above the start', f'{relative.max():.2f}', 'kJ/mol')
        out.value('NEB', 'Reaction energy', f'{relative[-1]:.2f}', 'kJ/mol')
        out.banner('CI-NEB CONVERGED' if converged else 'CI-NEB NOT CONVERGED - the last path was written')


def ts_recorder(folder, elements, report):
    """(neb.out report, trace) for house_of_monkey.common.saddle.characterize; trace is None if nothing is printed or saved."""
    out = own_file(folder, report)
    save = out.saves('print_ts_trj','medium')
    if not save and not out.shows('medium'):
        return out, None
    titles = dict(ts='Transition state search', downhill_1='Downhill from the TS, side 1',
                  downhill_2='Downhill from the TS, side 2')

    def trace(kind):
        path = folder/'ts-pos.xyz' if kind == 'ts' else folder/'details'/f'{kind}-pos.xyz'
        if save:
            path.parent.mkdir(exist_ok=True)
        return InBohr(out, 'TS' if kind == 'ts' else 'OPT', titles[kind], Trajectory(path, elements) if save else None)
    return out, trace


class InBohr(Steps):
    def __call__(self, x, energy, gradient):
        super().__call__(np.asarray(x)*BOHR, energy, gradient)
