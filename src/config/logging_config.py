# author: Myron Kukhta (xkukht01)
from pydantic import BaseModel

class LoggingConfig(BaseModel):
    log_in_cli:bool
    log_in_cli_per_step:bool
    log_in_cli_shape_output_batch:bool
    wandb_enable:bool
    wandb_project_name:str
    wandb_experiment_name:str
    logging_each_n_step: int
    random_gen_output:int    
    path_to_best_model:str
    path_to_last_model:str
    path_to_log_file:str
