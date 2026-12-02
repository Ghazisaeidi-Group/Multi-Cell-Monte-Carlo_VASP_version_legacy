import os
import shutil
import tarfile
import numpy as np
import random
from collections import Counter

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
                # save_log("Current POSCAR has elements not found in ./POSCAR")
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
            # record_move('copying RELAX INCAR for cell {}'.format(cell))
          #  doRelax = 0 # reset doRelax !!! should not be here
        else:
            shutil.copy('INCAR_{}'.format(cell), '{}/INCAR'.format(path))
            # record_move('copying MC INCAR for cell {}'.format(cell))
        shutil.copy('KPOINTS_{}'.format(cell), '{}/KPOINTS'.format(path))
        shutil.copy('{}/POSCAR'.format(path), '{}/CONTCAR'.format(path))

    def flip(self):
        """"Flip a random atom in this POSCAR."""
        p = Poscar('OSCAR')
        (r1, r2) = np.random.randint(p.total_atoms, size=2)
        elem1 = self.atom_types_index[r1]
        elem2 = np.random.randint(p.total_elements)
        # record_move('Attempting to flip atom '+str(self.element_names[elem1])+' to '+str(self.element_names[elem2]))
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
            # record_move('Attempting to swap atom '+str(self.element_names[e1])+' and '+str(self.element_names[e2]))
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

    def flipAtom(self,a1,e2):
        # this one is designed to change a certain Atom 1 to element 2 
        self.element_counts[self.atom_types_index[a1]] -= 1
        self.element_counts[e2] += 1
        self.atom_types_index[a1] = e2
        sort = np.argsort(self.atom_types_index)
        self.atom_coordinates = self.atom_coordinates[sort, :]
        self.atom_types_index = self.atom_types_index[sort]


    def neighbor(self, r1, r2):
        """Calculate number of pairs between r1/r2."""
        if not (self.coordinate_mode[0] == 'd' or
                self.coordinate_mode[0] == 'D'):
            # save_log("POSCAR must be in direct mode.")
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



if not os.path.exists(INPUT_FILE):
    # save_log("No mc2.in file found!")
    exit()
with open(INPUT_FILE) as f:
    lines = f.readlines()
if len(lines) == 0:
    # save_log("The file mc2.in is empty!")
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

def save_log(line):
    """Save a line to the LOG_FILE."""
    with open(LOG_FILE, 'a+') as f:
        f.write(line + '\n')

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




def check_path_empty(path):
    # Check if the target path exists. if not then create one. 
    # If already exists, make it empty of files (not subfolders)
    if not os.path.exists(path):
        os.mkdir(path)
    elif len(os.listdir(path)) != 0:       # Clear the folder at the beginning
        for filename in os.listdir(path):
            file_path = os.path.join(path,filename)
            if os.path.isfile(file_path):
                os.remove(file_path)    

def edwin_test():
    # This is the widom particle insertion test
    # It will save a dmu.txt for each cell
    global doRelax
    og_doRelax = doRelax
    doRelax = 0
    with open(RESULTS_FILE) as f:
                last = f.readlines()[-1].split()
    laststep = int(last[0])
    num_of_elements = len(initial_c)
    base_energy = np.zeros(num_of_elements)
    for i in range(N_CELL):
        k = (i + 1) * (num_of_elements + 1)
        base_energy[i] = float(last[k])    # These are the cell energies of the last accepted step
    ## Create the temporary folder that contains the CONTCAR files
    edwin_path = 'chemical_potential_test'
    check_path_empty(edwin_path)
    for z in range(N_CELL):  # Do the following things for each simulation cell
        # Untar the CONTCAR files and rename them as POSCAR_{}
        contcar_file = 'CONTCAR_{}_{}'.format(laststep,z+1)   # The target CONTCAR files in the Files.tar archive
        with tarfile.open('Files.tar','r') as tar:
            if contcar_file in tar.getnames():
                tar.extract(contcar_file,path=edwin_path)
                old_name = os.path.join(edwin_path,contcar_file)
                new_name = os.path.join(edwin_path,'POSCAR_{}'.format(z+1))
                os.rename(old_name,new_name)
            else:
                print('Requested CONTCAR file does not exist in the .tar archive!!')
    # Create subfolders for each type of element pairs for each cell
    for z in range(N_CELL):
        dmu = np.zeros([num_of_elements,num_of_elements])
        dmu_sym = np.zeros([num_of_elements,num_of_elements])
        log_mat = np.zeros([num_of_elements,num_of_elements])
    #for z in range(1):  # For test purpose 
        poscar_file = os.path.join(edwin_path,'POSCAR_{}'.format(z+1))
        p = Poscar(poscar_file)
        # print(p.element_counts)
        # # The attempting moves for each cell should be N_atoms * (N_elements - 1)
        starting_id = 0
        # print(p.element_counts)
        for i in range(num_of_elements):
            for j in range(num_of_elements):
                if p.element_counts[i] > 0 and i!=j:
                    log_term = 0
                    for k in range(p.element_counts[i]):
                        # Remember if p.flip , then p is changed and no longer the original p
                        # So p is re-read here as p0
                        p0 = Poscar(poscar_file)
                        a1 = starting_id + k
                        sub_path = os.path.join(edwin_path,'cell_{}_{}_{}'.format(z+1,a1,j))
                        check_path_empty(sub_path)
                        p0.flipAtom(a1,j)
                        p0.output(sub_path,z+1)
                        run_job(sub_path)
                        ## Read energy from OSZICAR file
                        oszicar_file = os.path.join(sub_path,'OSZICAR')
                        if os.path.exists(oszicar_file):
                            with open(oszicar_file) as f:
                                last = f.readlines()[-1]
                                readin_energy = float(last.split("E0=")[1].split()[0]) # The energy is the one after "E0="
                                d_energy = readin_energy - base_energy[z]    # dU term for current flip
                                log_term += p.element_counts[i]/(p.element_counts[j]+1) * np.exp(-d_energy * COULOMB / BOLTZMANN / TEMPERATURE)
                    log_mat[i,j] = log_term  # This is for making the dmu matrix symmetric (i.e. making i,j and j,i together)
                    dmu[i,j] = - BOLTZMANN/COULOMB*TEMPERATURE* np.log(log_term/p.element_counts[i]) 
                        # here i,j pairs are for the delt_mu term
            starting_id += p.element_counts[i]
        for i in range(num_of_elements):
            for j in range(num_of_elements):
                    if i!=j:
                        dmu_sym[i,j] = (dmu[i,j]*p.element_counts[i]-dmu[j,i]*p.element_counts[j])/(p.element_counts[i]+p.element_counts[j])         
        dmu_path = os.path.join(edwin_path,'dmu_{}.txt'.format(z+1))
        overall_dmu_path = 'dmu_{}_{}.txt'.format(laststep,z+1)
        np.savetxt(dmu_path,dmu_sym,fmt='%.8f')
        np.savetxt(overall_dmu_path,dmu_sym,fmt='%.8f')
    doRelax = og_doRelax
    
edwin_test()
