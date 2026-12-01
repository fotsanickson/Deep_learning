import sys, torch
from torch.utils.data import DataLoader

from data import CustomDatasetOne
from utile import BOARD_SIZE
from networks_e2508372 import MLP



if torch.cuda.is_available():
    device = torch.device("cuda:0")
else:
    device = torch.device("cpu")
    
print('Running on ' + str(device))

len_samples=1

dataset_conf={}  
# self.filelist : a list of all games for train/dev/test
dataset_conf["filelist"]="train.txt"
#len_samples is 1 for one2one but it can be more than 1 for seq2one modeling
dataset_conf["len_samples"]=len_samples
dataset_conf["path_dataset"]="../dataset/othello_games.h5"
dataset_conf['batch_size']=1000

print("Training Dataste ... ")
ds_train = CustomDatasetOne(dataset_conf,load_data_once4all=True)
trainSet = DataLoader(ds_train, batch_size=dataset_conf['batch_size'])

dataset_conf={}  
# self.filelist : a list of all games for train/dev/test
dataset_conf["filelist"]="dev.txt"
#len_samples is 1 for one2one but it can be more than 1 for seq2one modeling
dataset_conf["len_samples"]=len_samples
dataset_conf["path_dataset"]="../dataset/othello_games.h5"
dataset_conf['batch_size']=1000

print("Development Dataste ... ")
ds_dev = CustomDatasetOne(dataset_conf,load_data_once4all=True)
devSet = DataLoader(ds_dev, batch_size=dataset_conf['batch_size'])

conf={}
conf["board_size"]=BOARD_SIZE
version=sys.argv[1]   # <-- A CHANGER à chaque nouvelle version du modèle (v2, v3, ...)
conf["path_save"]="models/MLP_"+version   # un dossier par version : tous les .pt y restent ; JSON dans experiments/
conf['epoch']=200
conf["earlyStopping"]=20
conf["len_inpout_seq"]=len_samples
conf["LSTM_conf"]={}
conf["LSTM_conf"]["hidden_dim"]=128

model = MLP(conf).to(device)
opt = getattr(torch.optim, sys.argv[3])(model.parameters(), lr=float(sys.argv[2]), **({"momentum": 0.9} if sys.argv[3] == "SGD" else {}))

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

n = count_parameters(model)
print("Number of parameters: %s" % n)

best_epoch=model.train_all(trainSet,
                       devSet,
                       conf['epoch'],
                       device, opt)

# model = torch.load(conf["path_save"] + '/model_2.pt')
# model.eval()
# train_clas_rep=model.evaluate(trainSet, device)
# acc_train=train_clas_rep["weighted avg"]["recall"]
# print(f"Accuracy Train:{round(100*acc_train,2)}%")

