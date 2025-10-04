#!/bin/bash
#OAR -n ensemble_perf_var_test_data
#OAR -l /gpu_device=1,walltime=48:00:00
#OAR -p host='igrida-abacus16.irisa.fr' AND gpu='YES'
#OAR -O ./OAR_adeschem_%jobid%.stdout
#OAR -E ./OAR_adeschem_%jobid%.stderr

. /etc/profile.d/modules.sh

module load pytorch/1.10.0-py3.8
cd /net/serpico-fs2/adeschem/environments 
source smp_latest/bin/activate # active l'environnement
nvidia-smi
cd /net/serpico-fs2/adeschem/code/detection_boosting/experiments
python ensemble_perf_variation.py
