import sys
from recbole.quick_start import run_recbole
ep = int(sys.argv[1]) if len(sys.argv) > 1 else 10
model = sys.argv[2] if len(sys.argv) > 2 else "SimGCF"
run_recbole(model=model, dataset="gowalla", config_file_list=["configs/config_gowalla.yaml"],
            config_dict={"epochs": ep, "eval_step": ep, "eval_batch_size": 4096000, "gpu_id": "-1",
                         "data_path": "dataset/", "show_progress": False})
