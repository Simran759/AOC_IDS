import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import TensorDataset
from sklearn.model_selection import train_test_split
from utils import *

import argparse
import warnings

warnings.filterwarnings('ignore')


parser = argparse.ArgumentParser(description='Enhanced AOC-IDS')

parser.add_argument("--dataset", type=str, default='nsl')
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--epoch_1", type=int, default=1)
parser.add_argument("--percent", type=float, default=0.8)
parser.add_argument("--flip_percent", type=float, default=0.1)
parser.add_argument("--sample_interval", type=int, default=2000)
parser.add_argument("--cuda", type=str, default="0")

args = parser.parse_args()

dataset = args.dataset
epochs = args.epochs
epoch_1 = args.epoch_1
percent = args.percent
flip_percent = args.flip_percent
sample_interval = args.sample_interval
cuda_num = args.cuda


initial_temperature = 0.02
bs = 128
seed = 5009
seed_round = 5

confidence_threshold = 0.75


if dataset == 'nsl':
    input_dim = 121
else:
    input_dim = 196


if dataset == 'nsl':

    train_path = "NSL_pre_data/PKDDTrain+.csv"
    test_path = "NSL_pre_data/PKDDTest+.csv"

    train_data = load_data(train_path)
    test_data = load_data(test_path)

    splitter = SplitData(dataset='nsl')

    x_train, y_train = splitter.transform(
        train_data,
        labels='labels2'
    )

    x_test, y_test = splitter.transform(
        test_data,
        labels='labels2'
    )

else:

    train_path = "UNSW_pre_data/UNSWTrain.csv"
    test_path = "UNSW_pre_data/UNSWTest.csv"

    train_data = load_data(train_path)
    test_data = load_data(test_path)

    splitter = SplitData(dataset='unsw')

    x_train, y_train = splitter.transform(
        train_data,
        labels='label'
    )

    x_test, y_test = splitter.transform(
        test_data,
        labels='label'
    )


x_train = torch.FloatTensor(x_train)
y_train = torch.LongTensor(y_train)

x_test = torch.FloatTensor(x_test)
y_test = torch.LongTensor(y_test)

device = torch.device(
    "cuda:" + cuda_num if torch.cuda.is_available() else "cpu"
)


for i in range(seed_round):

    current_seed = seed + i

    setup_seed(current_seed)

    online_x_train, online_x_test, online_y_train, online_y_test = train_test_split(
        x_train,
        y_train,
        test_size=percent,
        random_state=current_seed
    )

    train_ds = TensorDataset(
        online_x_train,
        online_y_train
    )

    train_loader = torch.utils.data.DataLoader(
        dataset=train_ds,
        batch_size=bs,
        shuffle=True
    )

   
    model = AttentionAE(input_dim).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5
    )

    
    model.train()

    for epoch in range(epochs):

        print('seed = ', current_seed,
              ', first round: epoch = ', epoch)

        
        current_temp = max(
            0.005,
            initial_temperature * (0.995 ** epoch)
        )

        criterion = CRCLoss(device, current_temp)

        for j, data in enumerate(train_loader, 0):

            inputs, labels = data

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            features, recon_vec = model(inputs)

            
            contrastive_loss_encoder = criterion(
                features,
                labels
            )

            contrastive_loss_decoder = criterion(
                recon_vec,
                labels
            )

            recon_loss = F.mse_loss(
                recon_vec,
                inputs
            )

            loss = (
                contrastive_loss_encoder
                + 0.5 * contrastive_loss_decoder
                + 0.05 * recon_loss
            )

            loss.backward()

            optimizer.step()

  
    x_train = x_train.to(device)
    x_test = x_test.to(device)

    online_x_train = online_x_train.to(device)
    online_y_train = online_y_train.to(device)

    x_train_this_epoch = online_x_train.clone()

    x_test_left_epoch = online_x_test.clone().to(device)

    y_train_this_epoch = online_y_train.clone()

    y_test_left_epoch = online_y_test.clone()

    y_train_detection = y_train_this_epoch

    count = 0

    while len(x_test_left_epoch) > 0:

        print('seed = ', current_seed,
              ', online iteration = ', count)

        count += 1

       
        if len(x_test_left_epoch) < sample_interval:

            x_test_this_epoch = x_test_left_epoch.clone()

            x_test_left_epoch.resize_(0)

        else:

            x_test_this_epoch = x_test_left_epoch[
                :sample_interval
            ].clone()

            x_test_left_epoch = x_test_left_epoch[
                sample_interval:
            ]

       
        normal_temp = torch.mean(

            F.normalize(

                model(

                    online_x_train[
                        (online_y_train == 0).squeeze()
                    ]

                )[0],

                p=2,
                dim=1

            ),

            dim=0
        )

        normal_recon_temp = torch.mean(

            F.normalize(

                model(

                    online_x_train[
                        (online_y_train == 0).squeeze()
                    ]

                )[1],

                p=2,
                dim=1

            ),

            dim=0
        )

       
        predict_label, confidence_scores = evaluate(

            normal_temp,
            normal_recon_temp,

            x_train_this_epoch,
            y_train_detection,

            x_test_this_epoch,

            0,

            model,

            get_confidence=True
        )

       
        high_conf_mask = (
            confidence_scores > confidence_threshold
        )

        x_test_this_epoch = x_test_this_epoch[
            high_conf_mask
        ]

        y_test_pred_this_epoch = predict_label[
            high_conf_mask
        ]

        
        if len(y_test_pred_this_epoch) == 0:
            continue

       
        num_zero = int(
            flip_percent *
            y_test_pred_this_epoch.shape[0]
        )

        if num_zero > 0:

            zero_indices = np.random.choice(

                y_test_pred_this_epoch.shape[0],

                num_zero,

                replace=False
            )

            y_test_pred_this_epoch[
                zero_indices
            ] = 1 - y_test_pred_this_epoch[
                zero_indices
            ]

       
        y_train_detection = torch.cat(

            (
                y_train_detection.to(device),

                torch.tensor(
                    y_test_pred_this_epoch
                ).to(device)
            )
        )

        x_train_this_epoch = torch.cat(

            (
                x_train_this_epoch.to(device),

                x_test_this_epoch.to(device)
            )
        )

        y_train_this_epoch = torch.cat(

            (
                y_train_this_epoch.to(device),

                torch.tensor(
                    y_test_pred_this_epoch
                ).to(device)
            )
        )

        
        train_ds = TensorDataset(

            x_train_this_epoch,

            y_train_this_epoch
        )

        train_loader = torch.utils.data.DataLoader(

            dataset=train_ds,

            batch_size=bs,

            shuffle=True
        )

        model.train()

        for epoch in range(epoch_1):

            for j, data in enumerate(train_loader, 0):

                inputs, labels = data

                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                features, recon_vec = model(inputs)

                current_temp = max(
                    0.005,
                    initial_temperature * (0.995 ** epoch)
                )

                criterion = CRCLoss(
                    device,
                    current_temp
                )

                contrastive_loss_encoder = criterion(
                    features,
                    labels
                )

                contrastive_loss_decoder = criterion(
                    recon_vec,
                    labels
                )

                recon_loss = F.mse_loss(
                    recon_vec,
                    inputs
                )

                loss = (
                    contrastive_loss_encoder
                    + 0.5 * contrastive_loss_decoder
                    + 0.05 * recon_loss
                )

                loss.backward()

                optimizer.step()

  
    normal_temp = torch.mean(

        F.normalize(

            model(

                online_x_train[
                    (online_y_train == 0).squeeze()
                ]

            )[0],

            p=2,
            dim=1

        ),

        dim=0
    )

    normal_recon_temp = torch.mean(

        F.normalize(

            model(

                online_x_train[
                    (online_y_train == 0).squeeze()
                ]

            )[1],

            p=2,
            dim=1

        ),

        dim=0
    )

    res_en, res_de, res_final = evaluate(

        normal_temp,
        normal_recon_temp,

        x_train_this_epoch,
        y_train_detection,

        x_test,
        y_test,

        model
    )

    acc, prec, rec, f1 = res_final

    print("\n==========================")
    print("FINAL RESULT")
    print("==========================")

    
    print("Accuracy :", round(acc * 100, 2))
    print("Precision:", round(prec * 100, 2))
    print("Recall   :", round(rec * 100, 2))
    print("F1 Score :", round(f1 * 100, 2))