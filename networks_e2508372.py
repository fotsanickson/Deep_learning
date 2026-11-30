import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report

from tqdm import tqdm
import numpy as np
import os
import time
import json
import glob
from datetime import datetime


def loss_fnc(predictions, targets):
    return nn.CrossEntropyLoss()(input=predictions,target=targets)


def log_experiment(model, optimizer, train_loader, num_epoch, best_epoch, hist, json_dir="experiments"):
    """Suivi : écrit experiments/<MODELE>_<version>.json pour la version qui vient d'être entraînée.
    Le nom vient du dossier de sauvegarde, ex. models/MLP_v1 -> experiments/MLP_v1.json."""
    exp_id = os.path.basename(os.path.normpath(model.path_save))
    i = best_epoch - 1
    saved = sorted(int(os.path.basename(f)[6:-3]) for f in glob.glob(os.path.join(model.path_save, "model_*.pt")))
    entry = {
        "id": exp_id,
        "model": exp_id.rsplit("_", 1)[0],
        "version": exp_id.rsplit("_", 1)[1],
        "date": datetime.now().isoformat(timespec="seconds"),
        "status": "terminee",
        "code": "networks_.py (code du prof, sans correction)",
        "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer": type(optimizer).__name__,
        "lr": optimizer.defaults["lr"],
        "batch_size": train_loader.batch_size,
        "max_epochs": num_epoch,
        "early_stopping": model.earlyStopping,
        "len_samples": model.len_inpout_seq,
        "epochs_run": len(hist["dev_acc"]),
        "best_epoch": best_epoch,
        "best_metrics": {k: v[i] for k, v in hist.items()},
        "best_model_path": os.path.join(model.path_save, "model_" + str(best_epoch) + ".pt"),
        "checkpoints_epochs": saved,
        "history": hist,
        "legal_move_ratio": None,
        "win_ratio": None,
        "test_results": None,
        "conclusion": None,
    }
    os.makedirs(json_dir, exist_ok=True)
    with open(os.path.join(json_dir, exp_id + ".json"), "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2, ensure_ascii=False)


class MLP(nn.Module):
    def __init__(self, conf):
        """
        Multi-Layer Perceptron (MLP) model for the Othello game.

        Parameters:
        - conf (dict): Configuration dictionary containing model parameters.
        """
        
        super(MLP, self).__init__()  
        
        self.board_size=conf["board_size"]
        self.path_save=conf["path_save"]
        self.earlyStopping=conf["earlyStopping"]
        self.len_inpout_seq=conf["len_inpout_seq"]

        # Define the layers of the MLP
        self.lin1 = nn.Linear(self.board_size*self.board_size, 128)
        self.lin2 = nn.Linear(128, 128)
        self.lin3 = nn.Linear(128, self.board_size*self.board_size)
        self.dropout = nn.Dropout(p=0.1)
        
    def forward(self, seq):
        """
        Forward pass of the MLP.

        Parameters:
        - seq (torch.Tensor): A state of board as Input.

        Returns:
        - torch.Tensor: Output probabilities after applying softmax.
        """
        seq=seq.squeeze()
        if len(seq.shape)>2:
            seq=torch.flatten(seq, start_dim=1)
        else:
            seq=torch.flatten(seq, start_dim=0)
        x = self.lin1(seq)
        x = self.lin2(x)
        outp = self.lin3(x)
        return F.softmax(outp, dim=-1)
    
    def train_all(self, train, dev, num_epoch, device, optimizer):
        os.makedirs(f"{self.path_save}")   # erreur volontaire si la version existe déjà : on n'écrase jamais une version
        best_dev = 0.0
        notchange=0 # to manage earlystopping
        train_acc_list=[]
        dev_acc_list=[]
        run_loss_list=[]
        train_loss_list=[]
        dev_loss_list=[]
        best_state_dict=None
        init_time=time.time()
        for epoch in range(1, num_epoch+1):
            start_time=time.time()
            loss = 0.0
            nb_batch =  0
            loss_batch = 0
            for batch, labels, _ in tqdm(train):
                outputs =self(batch.float().to(device))
                loss = loss_fnc(outputs,labels.clone().detach().float().to(device))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                nb_batch += 1
                loss_batch += loss.item()
            print("epoch : " + str(epoch) + "/" + str(num_epoch) + ' - loss = '+\
                  str(loss_batch/nb_batch))
            run_loss_list.append(loss_batch/nb_batch)
            last_training=time.time()-start_time

            self.eval()

            train_clas_rep=self.evaluate(train, device)
            acc_train=train_clas_rep["weighted avg"]["recall"]
            train_acc_list.append(acc_train)
            train_loss_list.append(train_clas_rep["loss"])

            dev_clas_rep=self.evaluate(dev, device)
            acc_dev=dev_clas_rep["weighted avg"]["recall"]
            dev_acc_list.append(acc_dev)
            dev_loss_list.append(dev_clas_rep["loss"])

            last_prediction=time.time()-last_training-start_time

            print(f"Accuracy Train:{round(100*acc_train,2)}%, Dev:{round(100*acc_dev,2)}% ;",
                  f"Time:{round(time.time()-init_time)}",
                  f"(last_train:{round(last_training)}sec, last_pred:{round(last_prediction)}sec)")

            if acc_dev > best_dev or best_dev == 0.0:
                notchange=0

                best_state_dict={k: v.detach().clone() for k, v in self.state_dict().items()}
                # TorchScript embeds the model's code together with its weights,
                # so the checkpoint is self-contained: it can be reloaded (e.g. by
                # game.py for a league match) without importing this class.
                torch.jit.script(self).save(self.path_save + '/model_' + str(epoch) + '.pt')
                best_dev = acc_dev
                best_epoch = epoch
            else:
                notchange+=1
                if notchange>self.earlyStopping:
                    break

            self.train()

            print("*"*15,f"The best score on DEV {best_epoch} :{round(100*best_dev,3)}%")

        self.load_state_dict(best_state_dict)
        self.eval()
        _clas_rep = self.evaluate(dev, device)
        print(f"Recalculing the best DEV: WAcc : {100*_clas_rep['weighted avg']['recall']}%")

        log_experiment(self, optimizer, train, num_epoch, best_epoch,
                       {"train_loss_running": run_loss_list, "train_loss": train_loss_list, "dev_loss": dev_loss_list,
                        "train_acc": train_acc_list, "dev_acc": dev_acc_list})

        return best_epoch


    def evaluate(self,test_loader, device):

        all_predicts=[]
        all_targets=[]
        loss_sum=0.0

        for data, target,_ in tqdm(test_loader):
            output = self(data.float().to(device))
            loss_sum += loss_fnc(output, target.float().to(device)).item()*len(target)
            predicted=output.argmax(dim=-1).cpu().detach().numpy()
            target=target.argmax(dim=-1).numpy()
            for i in range(len(predicted)):
                all_predicts.append(predicted[i])
                all_targets.append(target[i])
                           
        perf_rep=classification_report(all_targets,
                                      all_predicts,
                                      zero_division=1,
                                      digits=4,
                                      output_dict=True)
        
        perf_rep["loss"]=loss_sum/len(all_targets)
        return perf_rep
    
    

class LSTMs(nn.Module):
    def __init__(self, conf):
        """
        Long Short-Term Memory (LSTM) model for the Othello game.

        Parameters:
        - conf (dict): Configuration dictionary containing model parameters.
        """
        super(LSTMs, self).__init__()
        
        self.board_size=conf["board_size"]
        self.path_save=conf["path_save"]
        self.earlyStopping=conf["earlyStopping"]
        self.len_inpout_seq=conf["len_inpout_seq"]
        self.hidden_dim = conf["LSTM_conf"]["hidden_dim"]

         # Define the layers of the LSTM model
        self.lstm = nn.LSTM(self.board_size*self.board_size, self.hidden_dim,batch_first=True)
        
        #1st option: using hidden states
        # self.hidden2output = nn.Linear(self.hidden_dim*2, self.board_size*self.board_size)
        
        #2nd option: using output seauence
        self.hidden2output = nn.Linear(self.hidden_dim, self.board_size*self.board_size)
        
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, seq):
        """
        Forward pass of the LSTM model.

        Parameters:
        - seq (torch.Tensor): A series of borad states (history) as Input sequence.

        Returns:
        - torch.Tensor: Output probabilities after applying softmax.
        """
        seq=seq.squeeze()
        if len(seq.shape)>3:
            seq=torch.flatten(seq, start_dim=2)
        else:
            seq=torch.flatten(seq, start_dim=1)

        lstm_out, (hn, cn) = self.lstm(seq)
        
        #1st option: using hidden states as below
        # outp = self.hidden2output(torch.cat((hn,cn),-1))
        
        #2nd option: using output sequence as below 
        #(lstm_out[:,-1,:] pass only last vector of output sequence)
        if len(seq.shape)>2: # to manage the batch of sample
            # Training phase where input is batch of seq
            outp = self.hidden2output(lstm_out[:,-1,:])
            outp = F.softmax(outp, dim=1).squeeze()
        else:
            # Prediction phase where input is a single seq
            outp = self.hidden2output(lstm_out[-1,:])
            outp = F.softmax(outp, dim=-1).squeeze()
        
        return outp
    
    def train_all(self, train, dev, num_epoch, device, optimizer):
        os.makedirs(f"{self.path_save}")   # erreur volontaire si la version existe déjà : on n'écrase jamais une version
        best_dev = 0.0
        notchange=0
        train_acc_list=[]
        dev_acc_list=[]
        run_loss_list=[]
        train_loss_list=[]
        dev_loss_list=[]
        best_state_dict=None
        init_time=time.time()
        for epoch in range(1, num_epoch+1):
            start_time=time.time()
            loss = 0.0
            nb_batch =  0
            loss_batch = 0
            for batch, labels, _ in tqdm(train):
                outputs =self(batch.float().to(device))
                loss = loss_fnc(outputs,labels.clone().detach().float().to(device))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                nb_batch += 1
                loss_batch += loss.item()
            print("epoch : " + str(epoch) + "/" + str(num_epoch) + ' - loss = '+\
                  str(loss_batch/nb_batch))
            run_loss_list.append(loss_batch/nb_batch)
            last_training=time.time()-start_time

            self.eval()

            train_clas_rep=self.evaluate(train, device)
            acc_train=train_clas_rep["weighted avg"]["recall"]
            train_acc_list.append(acc_train)
            train_loss_list.append(train_clas_rep["loss"])

            dev_clas_rep=self.evaluate(dev, device)
            acc_dev=dev_clas_rep["weighted avg"]["recall"]
            dev_acc_list.append(acc_dev)
            dev_loss_list.append(dev_clas_rep["loss"])

            last_prediction=time.time()-last_training-start_time

            print(f"Accuracy Train:{round(100*acc_train,2)}%, Dev:{round(100*acc_dev,2)}% ;",
                  f"Time:{round(time.time()-init_time)}",
                  f"(last_train:{round(last_training)}, last_pred:{round(last_prediction)})")

            if acc_dev > best_dev or best_dev == 0.0:
                notchange=0

                best_state_dict={k: v.detach().clone() for k, v in self.state_dict().items()}
                # TorchScript embeds the model's code together with its weights,
                # so the checkpoint is self-contained: it can be reloaded (e.g. by
                # game.py for a league match) without importing this class.
                torch.jit.script(self).save(self.path_save + '/model_' + str(epoch) + '.pt')
                best_dev = acc_dev
                best_epoch = epoch
            else:
                notchange+=1
                if notchange>self.earlyStopping:
                    break

            self.train()

            print("*"*15,f"The best score on DEV {best_epoch} :{round(100*best_dev,3)}%")

        self.load_state_dict(best_state_dict)
        self.eval()
        _clas_rep = self.evaluate(dev, device)
        print(f"Recalculing the best DEV: WAcc : {100*_clas_rep['weighted avg']['recall']}%")

        log_experiment(self, optimizer, train, num_epoch, best_epoch,
                       {"train_loss_running": run_loss_list, "train_loss": train_loss_list, "dev_loss": dev_loss_list,
                        "train_acc": train_acc_list, "dev_acc": dev_acc_list})

        return best_epoch


    def evaluate(self,test_loader, device):

        all_predicts=[]
        all_targets=[]
        loss_sum=0.0

        for data, target_array,lengths in tqdm(test_loader):
            output = self(data.float().to(device))
            loss_sum += loss_fnc(output, target_array.float().to(device)).item()*len(target_array)
            predicted=output.argmax(dim=-1).cpu().clone().detach().numpy()
            target=target_array.argmax(dim=-1).numpy()
            for i in range(len(predicted)):
                all_predicts.append(predicted[i])
                all_targets.append(target[i])
                           
        perf_rep=classification_report(all_targets,
                                      all_predicts,
                                      zero_division=1,
                                      digits=4,
                                      output_dict=True)
        
        perf_rep["loss"]=loss_sum/len(all_targets)
        return perf_rep
            

