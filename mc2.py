import os
import re
import shutil
import tarfile
import time
import numpy as np
import random
from collections import Counter
from pymatgen.core.structure import Structure
import scipy.special

AVOGADRO    = 6.02214E23
BOLTZMANN   = 1.38064852E-23
COULOMB     = 1.60217662E-19
INPUT_FILE  = 'mc2.in'
RESULTS_FILE = 'Results'
REJECTED_FILE = 'Rejected'
TAR_FILE = 'Files.tar'
LOG_FILE = 'Logs'
STOP_FILE = 'stop'
flip_flag = 0   # global dynamic variable for flip determination
reject_flag = 0
swap_flag = 0 # for acceptance criterion   0 for flip  ; 1 for intraswap ; 2 for interswap
swapfactor = 1 # This one is for interswap acceptance criterion
doRelax = 0
mc_counter = 0
alt_mode = 0 
previous_mode = 'flip_all'

class Poscar(object):
    """Dealing with POSCAR from VASP."""

    def __init__(self, file_name):
        """"Read POSCAR file."""
        with open('OSCAR') as f:
            lines = f.readlines()
        element_names = lines[5].split()
        with open(file_name) as f:
            lines = f.readlines()
        self.header = lines[0]
        self.lattice_constant = float(lines[1].strip())
        self.lattice_vectors = np.zeros((3, 3))
        for i in range(3):
            self.lattice_vectors[i, :] = \
                [float(x) for x in lines[2 + i].split()]
        self.element_names = element_names
        self.element_counts = np.zeros(len(element_names), dtype=int)
        this_element_names = lines[5].split()
        this_element_counts = lines[6].split()
        matched = []
        for i in range(len(this_element_names)):
            if this_element_names[i] not in element_names:
                save_log("Current POSCAR has elements not found in ./POSCAR")
                exit()
            for j in range(len(element_names)):
                if this_element_names[i] == element_names[j]:
                    self.element_counts[j] = int(this_element_counts[i])
                    matched.append(j)
                    break
        self.total_elements = len(this_element_names)
        self.total_atoms = sum(self.element_counts)
        self.coordinate_mode = lines[7]
        self.atom_coordinates = np.zeros((self.total_atoms, 3))
        for i in range(self.total_atoms):
            self.atom_coordinates[i, :] = \
                [float(x) for x in lines[8 + i].split()[0:4]]
        self.atom_types_index = np.zeros(self.total_atoms, dtype=int)
        count = 0
        for i in range(len(this_element_names)):
            for j in range(int(this_element_counts[i])):
                self.atom_types_index[count] = matched[i]
                count += 1
        sort = np.argsort(self.atom_types_index)
        self.atom_coordinates = self.atom_coordinates[sort, :]
        self.atom_types_index = self.atom_types_index[sort]

    def output(self, path, cell):
        """Write POSCAR and POTCAR to given path."""
        global doRelax
        global swap_flag
        global alt_mode
        if not os.path.exists(path):
            os.mkdir(path)
        matched = [x for x, item in enumerate(self.element_counts) if item > 0]
        with open(path + '/POSCAR', 'w') as f:
            f.write(self.header)
            f.write(str(self.lattice_constant) + '\n')
            for i in range(3):
                f.write('{:14.8f}{:14.8f}{:14.8f}\n'.format(
                    *self.lattice_vectors[i, :]))
            f.write(' '.join([str(self.element_names[x])
                              for x in matched]) + '\n')
            f.write(' '.join([str(self.element_counts[x])
                              for x in matched]) + '\n')
            f.write(self.coordinate_mode)
            for i in range(self.total_atoms):
                f.write('{:14.8f}{:14.8f}{:14.8f}\n'.format(
                    *self.atom_coordinates[i, :]))
        with open('POTCAR') as f:
            lines = f.readlines()
        line_nums = [0]
        line_nums += [x + 1 for x, item in enumerate(lines)
                      if 'End of Dataset' in item]
        with open(path + '/POTCAR', 'w') as f:
            for i in matched:
                for j in range(line_nums[i], line_nums[i + 1]):
                    f.write(lines[j])
        if swap_flag == 3:
            shutil.copy('INCAR_MD', '{}/INCAR'.format(path))
        elif doRelax:
            shutil.copy('INCAR_RELAX', '{}/INCAR'.format(path))    # Modify this to choose different relax INCAR files
            record_move('copying RELAX INCAR for cell {}'.format(cell))
          #  doRelax = 0 # reset doRelax !!! should not be here
        else:
            shutil.copy('INCAR_{}'.format(cell), '{}/INCAR'.format(path))
            record_move('copying MC INCAR for cell {}'.format(cell))
        shutil.copy('KPOINTS_{}'.format(cell), '{}/KPOINTS'.format(path))
        shutil.copy('{}/POSCAR'.format(path), '{}/CONTCAR'.format(path))

    def flip(self):
        """"Flip a random atom in this POSCAR."""
        p = Poscar('OSCAR')
        (r1, r2) = np.random.randint(self.total_atoms, size=2)
        elem1 = self.atom_types_index[r1]
        elem2 = np.random.randint(p.total_elements)
        record_move('Attempting to flip atom '+str(self.element_names[elem1])+' to '+str(self.element_names[elem2]))
        if elem1 == elem2:
            return False
        else:
            self.element_counts[elem1] -= 1
            self.element_counts[elem2] += 1
            self.atom_types_index[r1] = elem2
            sort = np.argsort(self.atom_types_index)
            self.atom_coordinates = self.atom_coordinates[sort, :]
            self.atom_types_index = self.atom_types_index[sort]
            return True

    def intraswap(self):
        # in this section we are assuming the keys are in ascending order ( which should be true )
        c = Counter(self.atom_types_index)
        c_keys = list(c.keys())
        if len(c_keys) > 1:
            (k1,k2) = random.sample(range(len(c_keys)) , 2) # return the id of the keys in c_keys
            e1 = c_keys[k1]  # return the id of the 1st random element
            e2 = c_keys[k2]  # retrun the id of the 2nd rnadom element
            n1 = c.get(e1)   # total number of atoms of the 1st element
            n2 = c.get(e2)   # total number of atoms of the 2nd element
            r1 = np.random.randint(n1) # random number from [0, n1)
            r2 = np.random.randint(n2) # random number form [0, n2)
            for i in range(len(self.atom_types_index)):   # find the start number of element e1
                if self.atom_types_index[i] == e1:
                    start1 = i
                    break
            for i in range(len(self.atom_types_index)):   # find the start number of element e2
                if self.atom_types_index[i] == e2:
                    start2 = i
                    break
            # need to check if this start+r is the correct id
            self.atom_types_index[start1+r1] = e2    # exchange e1 and e2 
            self.atom_types_index[start2+r2] = e1
            sort = np.argsort(self.atom_types_index)
            self.atom_coordinates = self.atom_coordinates[sort, :]
            self.atom_types_index = self.atom_types_index[sort]
            record_move('Attempting to swap atom '+str(self.element_names[e1])+' and '+str(self.element_names[e2]))
            return True 
        else:
            return False
    
    def flipE1E2(self,e1,e2):
        # this one is designed to change element 1 to element 2 (-1   +2)
        # make sure to call this function only when there IS the source atom in that cell
        self.element_counts[e1] -= 1
        self.element_counts[e2] += 1
        rndlist = random.sample(range(self.total_atoms),self.total_atoms)    # Randomize the atom list
        for i in rndlist:
            if self.atom_types_index[i] == e1:
                self.atom_types_index[i] = e2 
                break
        sort = np.argsort(self.atom_types_index)
        self.atom_coordinates = self.atom_coordinates[sort, :]
        self.atom_types_index = self.atom_types_index[sort]


    def neighbor(self, r1, r2):
        """Calculate number of pairs between r1/r2."""
        if not (self.coordinate_mode[0] == 'd' or
                self.coordinate_mode[0] == 'D'):
            save_log("POSCAR must be in direct mode.")
            exit()
        total_bonds_per_atom = np.zeros(self.total_atoms, dtype=int)
        bond_lengths = np.zeros((self.total_atoms, 50), dtype=float)
        atomic_index = np.zeros((self.total_atoms, 50), dtype=int)
        element_index = np.zeros((self.total_atoms, 50), dtype=int)
        number_bonds = np.zeros((self.total_atoms, self.total_elements),
                                dtype=int)
        total_bonds = np.zeros((len(self.element_names), self.total_elements),
                               dtype=int)
        for i in range(self.total_atoms):
            xyz1 = np.dot(self.atom_coordinates[i, :], self.lattice_vectors)
            for j in range(self.total_atoms):
                for k in range(-2, 3):
                    for m in range(-2, 3):
                        for n in range(-2, 3):
                            xyz2 = np.dot(self.atom_coordinates[j, :] +
                                          [k, m, n], self.lattice_vectors)
                            dist = np.sum(np.power(xyz1 - xyz2, 2))
                            dist = np.power(dist, .5) * self.lattice_constant
                            if r1 < dist < r2:
                                bond_lengths[i, total_bonds_per_atom[i]] = dist
                                atomic_index[i, total_bonds_per_atom[i]] = j
                                element_index[i, total_bonds_per_atom[i]] = \
                                    self.atom_types_index[j]
                                total_bonds_per_atom[i] += 1
        for i in range(self.total_atoms):
            for j in range(total_bonds_per_atom[i]):
                number_bonds[i, element_index[i, j]] += 1
        count = 0
        for i in range(len(self.element_names)):
            for j in range(len(self.element_names)):
                for k in range(self.element_counts[i]):
                    total_bonds[i, j] += number_bonds[k + count, j]
            count += self.element_counts[i]
        total_bonds /= 2
        return total_bonds, total_bonds_per_atom

class Results(object):
    """Dealing with MC^2 results.
    """

    def __init__(self):
        """Read current results."""
        p = Poscar('OSCAR')
        #init_structs = glob.glob('POSCAR_*')
        self.total_cells = p.total_elements
        self.step = 0
        self.probability = 1.0
        self.compositions = np.zeros((N_CELL, self.total_cells))
        #self.potentials = np.zeros((self.total_cells, self.total_cells))
        self.cell_energy = np.zeros(N_CELL)
        #self.diff_energy = np.zeros(self.total_cells)
        self.ratio = np.zeros(N_CELL)
        self.total_energy = 0.0
        with open(RESULTS_FILE) as f:
            lines = f.readlines()
        if len(lines) == 1:
            self.read_next()
        else:
            self.read_results()

    def read_results(self):
        """Read results from RESULTS_FILE."""
        with open(RESULTS_FILE) as f:
            last = f.readlines()[-1].split()
        self.step = int(last[0])
        for i in range(N_CELL):
            for j in range(self.total_cells):
                k = i * (self.total_cells + 1) + j + 1
                self.compositions[i, j] = float(last[k])
            k = (i + 1) * (self.total_cells + 1)
            self.cell_energy[i] = float(last[k])
        self.ratio = np.array([float(x) / 100
                               for x in last[-N_CELL - 2:-2]])
        self.total_energy, self.probability = [float(x) for x in last[-2:]]
        # need to clean this 'prefactor' file somewhere 
        with open('prefactor') as f:
            last = f.readlines()[-1].split()
        self.prefactor = float(last[-1])

    def read_next(self):
        """Read results from TMP directories."""
        self.step += 1
        self.volume = []
        for i in range(N_CELL):
            p = Poscar('TMP-{}/POSCAR'.format(i + 1))
            self.compositions[i, :] = p.element_counts
            #self.potentials[i, :], e_fit = p.chemical_potential(3.1, 12)
            file_name = 'TMP-{}/OSZICAR'.format(i + 1)
            if os.path.exists(file_name):
                with open(file_name) as f:
                    last = f.readlines()[-1]
                    self.cell_energy[i] = float(last.split("E0=")[1].split()[0]) # The energy is the one after "E0="
            ## adding vibrational entropy
            ## I am using CONTCAR
            poscar_file = 'TMP-{}/CONTCAR'.format(i + 1)
            if os.path.exists(poscar_file):
               # vib_energy = cell_vib_energy(poscar_file,TEMPERATURE)
                vib_energy = 0
                self.cell_energy[i]=self.cell_energy[i]+vib_energy
            #self.diff_energy[i] = e_fit - self.cell_energy[i]
        #p = Poscar('POSCAR')
        #arr = np.array(inital_c)
        arr = np.array([initial_c])
        arr = np.concatenate((self.compositions.T, arr.T), axis=1)
        self.ratio = get_ratio(arr)
        self.total_energy = np.sum(self.cell_energy * self.ratio)
        # update acceptance criteria
        # N = np.sum(initial_c)  # total number of atoms in the system
        # factor = 0
        # for i in range(N_CELL):
        #     nn = sum (self.compositions[i,:]) # total number of atoms in ith cell/phase
        #     # record_move(str(self.step)+'   in cell '+str(i)+' nn is  '+str(nn)+'\n')
        #     contcar_file = 'TMP-{}/CONTCAR'.format(i + 1)
        #     crystal = Structure.from_file(contcar_file)
        #     s = -np.log(crystal.volume * AVOGADRO * 1e-30 / nn) # this thing goes into the exponential
        #     #gg is the gamma function version
        #     gg =  N*self.ratio[i]*np.log(N*self.ratio[i]*crystal.volume/nn)
        #     record_move(' gg in current cell is '+ str(gg))
        #     for k in self.compositions[i,:]:
        #         if k != 0:
        #             gg -= np.log(scipy.special.gamma(N*self.ratio[i]*k))
        #     ###
        #     for j in range(self.total_cells):
        #         xx = self.compositions[i,j] / nn
        #         if xx == 0:
        #            s = s
        #         else:
        #            s = s + xx * np.log(xx)
        #     factor = factor + (-N * self.ratio[i] * s)
        factor = 1
        self.prefactor = factor

    def add_results(self, file_name):
        """Add current results to given file."""
        with open(file_name, 'a+') as f:
            f.write('{:>5d}'.format(self.step))
            for i in range(N_CELL):
                for j in range(self.total_cells):
                    f.write('{:5.0f}'.format(self.compositions[i, j]))
                # for j in range(self.total_cells):
                #     f.write('{:6.2f}'.format(self.potentials[i, j]))
                f.write('{:10.3f}'.format(self.cell_energy[i]))
                # f.write('{:7.3f}'.format(self.diff_energy[i]))
                # f.write('{:10.3f}'.format(self.star_energy[i]))
            for i in range(N_CELL):
                f.write('{:7.2f}'.format(self.ratio[i] * 100))
            f.write('{:10.3f}{:5.2f}\n'.format(self.total_energy, 
                self.probability))
        with open('prefactor','a+') as f:
            f.write('{:>5d}'.format(self.step))
            f.write('{:10.2f}\n'.format(self.prefactor))

    def tar_file(self):
        """Add files to TAR_FILE"""
        with tarfile.open(TAR_FILE, 'a') as tar:
            for i in range(N_CELL):
                folder = 'TMP-{}'.format(i + 1)
                wanted = ['POSCAR', 'CONTCAR', 'OSZICAR', 'vasp.out']   # can change here to save OUTCAR files
                for j in wanted:
                    src = '{}/{}'.format(folder, j)
                    if os.path.exists(src):
                        dst = '{}_{}_{}'.format(j, self.step, i + 1)
                        tar.add(src, arcname=dst, recursive=False)
                if not os.path.exists('TMP'):
                    os.mkdir('TMP')
                shutil.copy('{}/CONTCAR'.format(folder),
                            'TMP/POSCAR_{}'.format(i + 1))


def clear_folders():
    """Clear all TMP folders."""
    p = Poscar('OSCAR')
    for i in range(N_CELL):
        folder = 'TMP-{}'.format(i + 1)
        if os.path.exists(folder):
            for j in os.listdir(folder):
                os.remove('{}/{}'.format(folder, j))


def save_log(line):
    """Save a line to the LOG_FILE."""
    with open(LOG_FILE, 'a+') as f:
        f.write(line + '\n')


def get_ratio(arr):
    """Calculate cell ratios from (n+1)*n input."""
    n = N_CELL
    X = arr[:, :n]
    C = arr[:, n]
    X = X/X.sum(axis=0)
    C = C/sum(C)
    X_inv = np.linalg.pinv(X)
    f = np.dot(X_inv,C)
    v = np.dot(X,f)
    if all(-1E-8 <= i <= 1+1E-8 for i in f) and all(abs(i) < 1E-6 for i in v-C):
        f = f/np.sum(f)
        return f
    else:
        return np.zeros(n)

def choose_cell_x(cells, choose_from_all = 0):
    '''choose one from the pool (cells)'''
    r = Results()
    prob = [r.ratio[i] for i in cells]
    if sum(prob) == 0 or choose_from_all == 1:        ## when this happens, choose with equal probability from these cells
        draw = np.random.choice(cells,1)
    else:
        normed = [i/sum(prob) for i in prob]
        draw = np.random.choice(cells,1,p=normed)
    return draw


def get_structure(mode):
    """Get structures for next step."""
    global flip_flag
    global reject_flag
    global swap_flag
    global swapfactor
    global doRelax
    global mc_counter
    global alt_mode
    global previous_mode
    global cell_to_flip
    global mcmoves_before_relax
    clear_folders()
    # this flip_all mode will reset flip_flag to 0
    if mode == 'flip_all': 
        record_move('flip_all mode activated')
        swap_flag = 0   
        previous_mode = mode              
        r = Results()
        folders = []
        record_move('doRelax state is '+str(doRelax))
        if doRelax:
            for i in range(N_CELL):
                record_move('working in cell '+str(i)+'    and doRelax is '+str(doRelax))
                p = Poscar('TMP/POSCAR_{}'.format(i + 1))
                folders.append('TMP-{}'.format(i + 1)) 
                p.output('TMP-{}'.format(i + 1), i + 1) 
            doRelax = 0 
            alt_mode = 1
            mc_counter = 0
        else:
            for i in range(N_CELL):
                p = Poscar('TMP/POSCAR_{}'.format(i + 1))
                record_move('working in cell '+str(i)+'    and doRelax is '+str(doRelax))
                if p.flip():    
                    # p.flip() is false when the flipped two atoms are the same element          
                    folders.append('TMP-{}'.format(i + 1))   # record the successful flip in folder TMP-i+1
                p.output('TMP-{}'.format(i + 1), i + 1)
            mc_counter+= 1
            if mc_counter == mcmoves_before_relax:
                doRelax = 1
                mc_counter = 0  
            alt_mode = 0 
        flip_flag = 0
        if len(folders) != 0:
            r.read_next()
            if np.sum(r.ratio) == 0:
                folders = []
        record_move('the folders are '+str(folders))
        return folders
    elif mode == 'flip_cell_x':
        record_move('flip_cell_x mode activated')
        swap_flag = 0 
        previous_mode = mode 
        if alt_mode ==1:
            cell_to_flip = choose_cell_x(list(range(N_CELL)),1)
        x = cell_to_flip     #x needs to be size 1 otherwise the for loop below should be changed !!!
        record_move('now working on cell '+ str(x)+' and doRelax is '+str(doRelax)+' and mc_counter is '+str(mc_counter)+'\n')
        r = Results()
        folders = []
        if doRelax:
            for i in range(N_CELL):
                record_move('working in cell '+str(i))
                p = Poscar('TMP/POSCAR_{}'.format(i + 1))
                if i in x:
                    folders.append('TMP-{}'.format(i + 1)) ## suppose there would have been a successful flip for cell x
                # Which means no matter cell x is flipped in the previous moves or not, we always relax this cell
                p.output('TMP-{}'.format(i + 1), i + 1)  
            # cell_to_flip = choose_cell_x(list(range(N_CELL)),1)  # after relaxation, choose a new random cell (can be the same) 
            flip_flag += 1
            doRelax = 0
            alt_mode = 1
            mc_counter = 0
        else:
            for i in range(N_CELL):
                record_move('working in cell '+str(i))
                p = Poscar('TMP/POSCAR_{}'.format(i + 1))
                if i in x:                   
                    if p.flip():
                        folders.append('TMP-{}'.format(i + 1)) 
                p.output('TMP-{}'.format(i + 1), i + 1)
            mc_counter+= 1
            if mc_counter == mcmoves_before_relax:
                doRelax = 1
                mc_counter = 0   
            alt_mode = 0       
        if len(folders) != 0:
            r.read_next()
            if np.sum(r.ratio) == 0:
                folders = []
        record_move('the folders are '+str(folders))
        return folders
    elif mode == 'flip_alt':
#        swap_prob = 0.5 + 0.25/(1+np.exp(-0.1*reject_flag))   ## increase the probability to do a swap if the number of consecutive rejected steps increases
        swap_prob = 0.5
        current_mode = previous_mode
        record_move('current flip flag is '+str(flip_flag))
        if alt_mode == 1:
         #   if flip_flag == FLIP_STEP:
          #      current_mode='flip_all'
            if np.random.rand() < swap_prob:
                current_mode='intraswap'  
            else:
                current_mode='flip_cell_x'
        return get_structure(current_mode)
    elif mode == 'intraswap':
        record_move('intraswap mode activated')
        swap_flag = 1
        previous_mode = mode 
        if alt_mode == 1:
            cell_to_flip = choose_cell_x(list(range(N_CELL))) 
        x = cell_to_flip     #x needs to be size 1 otherwise the for loop below should be changed !!!
        record_move('now working on cell '+ str(x)+' and doRelax is '+str(doRelax)+' and mc_counter is '+str(mc_counter)+'\n')
        r = Results()
        folders = []
        if doRelax:
            for i in range(N_CELL):
                record_move('working in cell '+str(i))
                p = Poscar('TMP/POSCAR_{}'.format(i + 1))
                if i in x:
                    folders.append('TMP-{}'.format(i + 1)) ## suppose there would have been a successful flip for cell x
                # Which means no matter cell x is flipped in the previous moves or not, we always relax this cell
                p.output('TMP-{}'.format(i + 1), i + 1)  
            # cell_to_flip = choose_cell_x(list(range(N_CELL)))  # after relaxation, choose a new random cell (can be the same) 
            flip_flag += 1
            doRelax = 0
            alt_mode = 1
            mc_counter = 0
        else:
            for i in range(N_CELL):
                record_move('working in cell '+str(i))
                p = Poscar('TMP/POSCAR_{}'.format(i + 1))
                if i in x:                   
                    if p.intraswap():
                        folders.append('TMP-{}'.format(i + 1)) 
                p.output('TMP-{}'.format(i + 1), i + 1)
            mc_counter+= 1
            if mc_counter == mcmoves_before_relax:
                doRelax = 1
                mc_counter = 0   
            alt_mode = 0       
        if len(folders) != 0:
            r.read_next()
            if np.sum(r.ratio) == 0:
                folders = []
        record_move('the folders are '+str(folders))
        return folders
    elif mode == 'interswap':
        swap_flag = 2
        previous_mode = mode 
        # This mode swap atoms between two different cells
        r = Results()
        folders = []
        L = random.sample(range(1,N_CELL+1),N_CELL)   # range is [1,N_cell+1)|This is to provide a random order to pick cells
        p1 = Poscar('TMP/POSCAR_{}'.format(L[0])) 
        for i in range(N_CELL-1):
            p2 = Poscar('TMP/POSCAR_{}'.format(L[i+1]))
            if p1.total_elements + p2.total_elements == 2:          #### If cell1 and cell2 both has only 1 element
                if p1.atom_types_index[0] == p2.atom_types_index[0]:
                   # print('They have the same element!')
                    continue   # If they have the same element, skip
                else:
                    e1 = p1.atom_types_index[0]
                    e2 = p2.atom_types_index[0]
                    n1 = p1.element_counts[e1]
                    n2 = p2.element_counts[e2]
                    swapfactor = n1*n2/((n1+1)*(n2+1))
                    p1.flipE1E2(e1,e2)
                    p2.flipE1E2(e2,e1)
                    p1.output('TMP-{}'.format(L[0]),L[0])
                    p2.output('TMP-{}'.format(L[i+1]),L[i+1])
                    
                    break
            elif p1.total_elements < p2.total_elements:
                a1 = np.random.randint(p1.total_atoms)
                e1 = p1.atom_types_index[a1]
                atom_list = random.sample(range(0,p2.total_atoms),p2.total_atoms) # range [0, p2.total_atoms)
                for i in atom_list:          # compare a random atom with e1 to see if it is the same one. Probabily not very efficient
                    if p2.atom_types_index[i] != e1:
                        e2 = p2.atom_types_index[i]
                        break
                n1 = p1.element_counts[e1]
                n2 = p2.element_counts[e2]
                swapfactor = n1*n2/((n1+1)*(n2+1))                
                p1.flipE1E2(e1,e2)
                p2.flipE1E2(e2,e1)
                p1.output('TMP-{}'.format(L[0]),L[0])
                p2.output('TMP-{}'.format(L[i+1]),L[i+1])
                break
            else:
                a2 = np.random.randint(p2.total_atoms)
                e2 = p2.atom_types_index[a2]
                atom_list = random.sample(range(0,p1.total_atoms),p1.total_atoms) # range [0, p2.total_atoms)
                for i in atom_list:
                    if p1.atom_types_index[i] != e2:
                        e1 = p1.atom_types_index[i]
                        break
                n1 = p1.element_counts[e1]
                n2 = p2.element_counts[e2]
                swapfactor = n1*n2/((n1+1)*(n2+1)) 
                p1.flipE1E2(e1,e2)
                p2.flipE1E2(e2,e1)
                p1.output('TMP-{}'.format(L[0]),L[0])
                p2.output('TMP-{}'.format(L[i+1]),L[i+1])
                break
        if len(folders) != 0:
            r.read_next()
            if np.sum(r.ratio) == 0:
                folders = []
        return folders
    elif mode == "MCMD":     ## Should add a function to sed Temperature in the INCAR file.
        swap_flag = 3
        # This mode swap two atoms in one cell
        r = Results()
        folders = []
        random_value = np.random.rand()
        sum_value = .0
        for i in range(N_CELL):
            p = Poscar('TMP/POSCAR_{}'.format(i + 1))
            if sum_value < random_value <= sum_value + r.ratio[i] and r.ratio[i] > 0.01:
                if p.intraswap():
                    folders = ['TMP-{}'.format(i + 1)]
            p.output('TMP-{}'.format(i + 1), i + 1)
            sum_value += r.ratio[i]
        reject_flag = 0
        if len(folders) != 0:
            r.read_next()
            if np.sum(r.ratio) == 0:
                folders = []
        return folders



def run_job(folder):
    """Run VASP under given folder."""
    if not os.path.exists(folder):
        save_log('Cannot find folder {} for VASP.'.format(folder))
        exit()
    cwd = os.getcwd()
    os.chdir('{}/{}'.format(cwd, folder))
    os.system('{} > vasp.out'.format(MPI_VASP))
    os.chdir(cwd)
    if not os.path.exists('{}/OSZICAR'.format(folder)):
        save_log('No OSZICAR under {} after running VASP.'.format(folder))
        exit()
    with open('{}/OSZICAR'.format(folder)) as f:
        last = f.readlines()[-1]
    if last.split()[1] != 'F=':
        save_log('VASP under {} is not finished.'.format(folder))
        exit()


def stop_check():
    """Check for manual stop."""
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
        save_log("Found stop file. Stopping...")
        exit()


def prepare():
    """Make sure all files exist."""
    wanted = ['INCAR', 'KPOINTS', 'POTCAR']
    for i in wanted:
        if not os.path.exists(i):
            save_log('{} not found.'.format(i))
            exit()
    with open(RESULTS_FILE, 'a+') as f:
        lines = f.readlines()
    if len(lines) > 1:
        return
    unwanted = [STOP_FILE, TAR_FILE, LOG_FILE, 'prefactor', 'recording']
    for i in unwanted:
        if os.path.exists(i):
            os.remove(i)
    clear_folders()
    line = '{:>{}}'.format('Step', 5)
    o = Poscar('OSCAR')
    for i in range(N_CELL):
        for j in range(o.total_elements):
            line += '{:>3}'.format(o.element_names[j])
        line += '{:>10}'.format('E_DFT')
    for i in range(N_CELL):
        line += '{:>7}'.format('x_{}%'.format(i + 1))
    line += '{:>10}{:>5}\n'.format('E({:.0f}K)'.format(TEMPERATURE), 'P')
    with open(RESULTS_FILE, 'w') as f:
        f.write(line)
    with open(REJECTED_FILE, 'w') as f:
        f.write(line)
    for i in range(N_CELL):
        p = Poscar('POSCAR_{}'.format(i+1))
        folder = 'TMP-{}'.format(i + 1)
        p.output(folder, i+1)
        run_job(folder)
    r = Results()
    r.add_results(RESULTS_FILE)
    r.tar_file()



if not os.path.exists(INPUT_FILE):
    save_log("No mc2.in file found!")
    exit()
with open(INPUT_FILE) as f:
    lines = f.readlines()
if len(lines) == 0:
    save_log("The file mc2.in is empty!")
    exit()
for line in lines:
    line = line.split('#', 1)[0].strip().split('=')
    if line[0].strip() == 'MPI_VASP':
        MPI_VASP = line[1].strip()
    elif line[0].strip() == 'TEMPERATURE':
        TEMPERATURE = float(line[1].strip())
    elif line[0].strip() == 'FLIP_STEP':
        FLIP_STEP = int(line[1].strip())
    elif line[0].strip() == 'INITIAL_C':
        INITIAL_C = list(line[1].strip().split(' '))
        initial_c = [float(i) for i in INITIAL_C]
    elif line[0].strip() == 'N_CELL':
        N_CELL = int(line[1].strip())
    elif line[0].strip() == 'MC_moves_before_relaxation':
        mcmoves_before_relax = int(line[1].strip())


def record_move(line):
    with open('recording','a+') as f:
        f.write(line+'\n')


prepare()
cell_to_flip = choose_cell_x(list(range(N_CELL)),1)
while True:
    stop_check()
    r = Results()
    record_move('current step is '+str(r.step))
   # if r.step <= (5*(mcmoves_before_relax+1)):
   #     folders = get_structure('flip_all')
   # else:
   #     folders = get_structure('flip_alt')
    folders = get_structure('flip_alt')
    if len(folders) == 0:
        r1 = Results()
        r1.step += 1
        r1.add_results(REJECTED_FILE)
        record_move('Rejected because of folders being empty')
        continue
    for folder in folders:
        run_job(folder)
    r1, r2 = Results(), Results()
    r2.read_next()
    save_log('{:>5d} {}\n'.format(r2.step, time.strftime("%Y-%m-%d %H:%M")))
    probability = np.exp((r1.total_energy - r2.total_energy) * N_CELL *
                         COULOMB / BOLTZMANN / TEMPERATURE)
    r2.probability = np.minimum(probability, 1.0)
    if np.random.rand() < r2.probability:
        r2.add_results(RESULTS_FILE)
        r2.tar_file()
        reject_flag = 0
        record_move('  Accepted  ')
        if r2.step >= 99999:
            save_log("Maximum step 99999 reached.")
            exit()
    else:
        record_move('  Rejected  ')
        r2.add_results(REJECTED_FILE)
        reject_flag += 1 





