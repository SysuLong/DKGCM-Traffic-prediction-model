import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from tslearn.clustering import TimeSeriesKMeans
from Mambalayer.mamba import Mamba
from torch.utils.data import Dataset, SubsetRandomSampler, DataLoader
import torch.optim.lr_scheduler as lr_scheduler
from torch.fft import rfft

class ChebConv(nn.Module):
    def __init__(self, in_features, out_features, K):
        """
        自定义切比雪夫图卷积层
        in_features: 输入特征维度
        out_features: 输出特征维度
        K: 切比雪夫多项式阶数
        """
        super(ChebConv, self).__init__()
        self.K = K
        self.linear = nn.Linear(K * in_features, out_features)

    def forward(self, x, L, lambda_max=2.0):
        """
        x: 输入特征 (num_nodes, in_features)
        L: 归一化的拉普拉斯矩阵 (num_nodes, num_nodes)
        """
        # 正确的维度处理 - x 只有两个维度
        num_nodes, in_features = x.shape

        # 计算切比雪夫多项式
        Tx_0 = x  # T0 = x

        # 初始化多项式列表
        Tx = [Tx_0]

        if self.K > 1:
            # 使用矩阵乘法代替 torch.mm 以提高兼容性
            Tx_1 = (2.0 / lambda_max) * torch.matmul(L, x) - Tx_0
            Tx.append(Tx_1)

            # 更高阶多项式
            for k in range(2, self.K):
                Tx_k = 2 * torch.matmul(L, Tx[-1]) - Tx[-2]
                Tx.append(Tx_k)

        Tx = torch.cat(Tx, dim=-1)

        return self.linear(Tx)

# 自定义数据集类
class SpatiotemporalDataset(Dataset):
    def __init__(self, data_file, input_window=30, forecast_horizon=5,):

        self.input_window = input_window
        self.forecast_horizon = forecast_horizon
        print(f"data_file shape: {data_file.shape}")  # 打印traffic_data的形状

        # 假设数据文件包含节点时间序列流量数据（例如，车辆流量）
        self.data = data_file[:, :, :]  # 取所有时间戳，所有节点，特征索引为0的交通流量数据

        self.n_samples = len(self.data) - input_window - forecast_horizon + 1

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # 输入：过去input_window天的数据
        x = self.data[idx: idx + self.input_window]
        y = self.data[
            idx + self.input_window: idx + self.input_window + self.forecast_horizon]  # 形状: (forecast_horizon, num_nodes, num_features)

        return x, y

class STGCNLayer(nn.Module):
    def __init__(self, in_channels, out_channels, K):
        super(STGCNLayer, self).__init__()

        self.graph_conv = ChebConv(in_channels, out_channels, K)

        self.linear = nn.Linear(out_channels, in_channels)

    def forward(self, L, x):

        batch_size, num_nodes, in_channels = x.shape

        batch_size = x.size(0)
        outputs = []

        for i in range(batch_size):
            node_features = x[i]  #  (N, T)
            out_graph = self.graph_conv( node_features,L)  #  (N, out_channels)
            out_graph = torch.relu(out_graph)

            out_graph = self.linear(out_graph)  #  (N, temporal_output_size)
            outputs.append(out_graph.unsqueeze(0))

        #  (B, N, temporal_output_size)
        return torch.cat(outputs, dim=0)  # (B, N, T)

class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.gamma = nn.Parameter(torch.ones(num_features))

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self.mean = x.mean(dim=(0, 1), keepdim=True)
            self.std = x.std(dim=(0, 1), keepdim=True) + self.eps
            x = (x - self.mean) / self.std * self.gamma + self.beta
        elif mode == 'denorm':
            x = (x - self.beta) / self.gamma * self.std + self.mean
        return x

# Inverted Embedding
class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: (B, N, L) or (B*L, N, H)
        x = self.value_embedding(x)
        return self.dropout(x)

# Encoder Layer for Mamba
class EncoderLayer(nn.Module):
    def __init__(self, mamba, mamba_r, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.mamba = mamba
        self.mamba_r = mamba_r
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        new_x = self.mamba(x) + self.mamba_r(x.flip(dims=[1])).flip(dims=[1])
        attn = None  # Placeholder for attention weights if needed

        x = x + new_x
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn

# Encoder for Mamba
class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns

# Inverted Embedding
class FourierAttentionEmbedding(nn.Module):
    def __init__(self, seq_len, hidden_dim, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        # 计算FFT后的频率点数
        self.n_freq = seq_len // 2 + 1  # 实信号FFT后非负频率的数量

        # 频域特征转换层
        self.freq_transform = nn.Linear(2 * self.n_freq, hidden_dim)

        # 时域特征投影层
        self.time_proj = nn.Linear(seq_len, hidden_dim)

        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softmax(dim=-1)  # 在时间维度上做softmax
        )

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        """
        x: (batch, num_nodes, seq_len)
        输出: (batch, num_nodes, hidden_dim)
        """
        B, N, L = x.shape
        assert L == self.seq_len, f"序列长度{L}与初始化长度{self.seq_len}不匹配"

        # 1. 时域特征处理
        time_feats = self.time_proj(x)  # (B, N, hidden_dim)

        # 2. 频域特征处理
        # 将节点维度合并到batch维度进行处理
        x_flat = x.view(B * N, L)  # (B*N, L)

        # 傅里叶变换 (实值FFT)
        x_freq = rfft(x_flat, dim=-1, norm='ortho')  # (B*N, n_freq)

        # 提取幅度谱和相位谱
        magnitude = torch.abs(x_freq)  # (B*N, n_freq)
        phase = torch.angle(x_freq)  # (B*N, n_freq)

        # 拼接频域特征
        freq_feats = torch.cat([magnitude, phase], dim=-1)  # (B*N, 2*n_freq)
        freq_feats = self.freq_transform(freq_feats)  # (B*N, hidden_dim)

        # 恢复节点维度
        freq_feats = freq_feats.view(B, N, self.hidden_dim)  # (B, N, hidden_dim)

        # 3. 特征融合 - 注意力机制
        # 复制时域特征以匹配维度
        time_feats_expanded = time_feats.unsqueeze(2)  # (B, N, 1, hidden_dim)
        freq_feats_expanded = freq_feats.unsqueeze(2)  # (B, N, 1, hidden_dim)

        # 拼接特征
        combined = torch.cat([time_feats_expanded, freq_feats_expanded], dim=2)  # (B, N, 2, hidden_dim)

        # 注意力权重计算
        attn_input = combined.view(B, N, 2 * self.hidden_dim)
        attn_weights = self.attention(attn_input)  # (B, N, 1)

        # 应用注意力权重
        attn_weights = attn_weights.unsqueeze(-1)  # (B, N, 1, 1)
        fused_feats = (attn_weights * combined).sum(dim=2)  # (B, N, hidden_dim)

        # 4. 输出处理
        fused_feats = self.dropout(fused_feats)
        fused_feats = self.layer_norm(fused_feats)

        return fused_feats

class DKGCM_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim, out_channels,num_nodes,seq_len, adj_matrix, dropout=0.2):
        super(DKGCM_Model, self).__init__()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 将邻接矩阵转换为张量
        self.adj_matrix = torch.from_numpy(adj_matrix).float() if isinstance(adj_matrix,
                                                                             np.ndarray) else adj_matrix.float()
        self.adj_matrix = self.adj_matrix.to(device)

        # 计算归一化拉普拉斯矩阵
        self.L = self.compute_laplacian(self.adj_matrix)

        # 使用STGCN层替换原来的GCN层
        self.stgcn_layer = STGCNLayer(seq_len, hidden_dim, K=3)  # K=3为切比雪夫多项式阶数

        self.enc_embedding = FourierAttentionEmbedding(seq_len=seq_len, hidden_dim=512, dropout=0.1)

        self.residual_conv = nn.Conv2d(input_dim, hidden_dim, kernel_size=(1, 1), stride=(1, 1))
        # LayerNorm 和 Dropout
        self.ln_gcn = nn.LayerNorm(hidden_dim)
        self.dropout_gcn = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden_dim)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    Mamba(d_model=512, d_state=32, d_conv=2, expand=1),
                    Mamba(d_model=512, d_state=32, d_conv=2, expand=1),
                    512,
                    2048,
                    dropout=0.1,
                    activation='gelu'
                )
            ],
            norm_layer=torch.nn.LayerNorm(512)
        )
        self.projector = nn.Linear(512, seq_len, bias=True)
        self.projector1 = nn.Linear(hidden_dim, input_dim, bias=True)
        self.projector2 = nn.Linear(input_dim, hidden_dim, bias=True)

        # 缓存参数
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

    def compute_laplacian(self, adj):
        """计算归一化的拉普拉斯矩阵"""
        """计算归一化的拉普拉斯矩阵"""
        num_nodes = adj.size(0)
        device = adj.device
        # 增加自环
        adj = adj + torch.eye(adj.size(0)).to(adj.device)

        # 计算度矩阵
        D = torch.diag(torch.sum(adj, dim=1))

        # 计算 D^{-1/2}
        D_inv_sqrt = torch.inverse(torch.sqrt(D))

        # 归一化拉普拉斯矩阵: L = I - D^{-1/2} A D^{-1/2}
        L = torch.eye(adj.size(0)).to(adj.device) - torch.mm(torch.mm(D_inv_sqrt, adj), D_inv_sqrt)

        return L

    def forward(self, x, adj_matrix):

        batch_size, seq_len, num_nodes, _ = x.shape

        x_stgcn = x.squeeze(-1).permute(0, 2, 1)  # (B, L, N, 1) -> (B, N, L)

        # 通过STGCN层处理
        x_gcn = self.stgcn_layer(self.L, x_stgcn)  # (B, N, L)

        # Apply inverted embedding after GCN layer
        enc_out = self.enc_embedding(x_gcn)

        # Pass through encoder layers
        mamba_output, ATT = self.encoder(enc_out)
        mamba_output = self.projector(mamba_output).permute(0, 2, 1)[:, :, :num_nodes]

        mamba_output = mamba_output.permute(0, 2, 1)
        mamba_output = torch.unsqueeze(mamba_output, dim=3)

        mamba_output = self.projector2(mamba_output)
        mamba_output=mamba_output.permute(0, 2, 1, 3)
        # Residual shortcut
        x_residual = self.residual_conv(x.permute(0, 3, 1, 2))
        x_residual = x_residual.permute(0, 2, 3, 1)

        x_residual1 = self.ln(F.relu(x_residual + mamba_output))
        x_residual2 = self.projector1(x_residual1)

        "GRPO"
        h = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        # Iteratively update latent state with a state-space update.
        h_list = []
        for t in range(seq_len):
            x_t = x_residual2[:, t, :]  # (batch, input_dim)
            # Compute the correction without activation first.
            correction = self.input_transform(x_t)
            # Update latent state using the ReLU activation applied to the entire sum.
            h = self.activation(self.M(h) + correction)
            h = self.dropout(h)
            # 将当前时间步的隐状态添加到列表中
            h_list.append(h)
        # 沿序列长度维度（即维度1）拼接所有隐状态
        h_all = torch.cat(h_list, dim=1)

        h_all = h_all.view(batch_size * self.num_nodes, self.seq_len, 64)  # 使用 .view 方法重新调整张量形状
        forecast = self.fc(h_all)
        policy_value = self.policy_net(h)
        # 恢复为(batch_size, num_nodes, out_channels)
        x = x.view(batch_size, self.seq_len, self.num_nodes, -1)

        return x, policy_value


def train_val_test_split(dataset, train_ratio=0.8, val_ratio=0.1):
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    split_train = int(np.floor(train_ratio * dataset_size))
    split_val = int(np.floor((train_ratio + val_ratio) * dataset_size))
    train_indices, val_indices, test_indices = indices[:split_train], indices[split_train:split_val], indices[split_val:]
    return (
        SubsetRandomSampler(train_indices),
        SubsetRandomSampler(val_indices),
        SubsetRandomSampler(test_indices)
    )

# 性能指标计算
def calculate_metrics(y_true, y_pred):
    # 如果输入是 NumPy 数组，转换为 PyTorch 张量
    if isinstance(y_true, np.ndarray):
        y_true = torch.tensor(y_true)
    if isinstance(y_pred, np.ndarray):
        y_pred = torch.tensor(y_pred)
    y_true = y_true.view(-1, y_true.shape[-1])  # 展平为 (batch_size * num_nodes, features)
    y_pred = y_pred.view(-1, y_pred.shape[-1])  # 展平为 (batch_size * num_nodes, features)
    y_true=y_true.cpu().detach().numpy()
    y_pred = y_pred.cpu().detach().numpy()
    # 计算 MAE, RMSE, MAPE
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100  # 防止除零
    return mae, rmse, mape
# 训练函数
def train_model(model, dataloader, optimizer, device,adj_matrix, revin, grad_clip=1.0,epsilon=0.1):
    model.train()
    total_loss = 0.0
    for x, y in dataloader:
        x = x.to(device).float()
        y = y.to(device).float()

        batch_size, seq_len, num_nodes, features = x.shape
        x = x.view(-1, num_nodes, features)
        x = revin(x, mode='norm')
        # 恢复原始形状
        x = x.view(batch_size, seq_len, num_nodes, features)

        optimizer.zero_grad()
        forecast,policy_value= model(x,adj_matrix)
        # 反归一化后计算损失
        forecast = forecast.reshape(-1, num_nodes, features)
        forecast = revin(forecast, mode='denorm')
        forecast = forecast.view(batch_size, seq_len, num_nodes, features)

        loss_mae = F.l1_loss(forecast, y)
        loss = loss_mae

        # GRPO-inspired policy loss:
        advantage = (y - forecast).mean(dim=1, keepdim=True)
        advantage = advantage.view(-1, 3)
        advantage = advantage[:, 0].unsqueeze(-1)
        baseline = 0.5  # chosen constant baseline
        r_t = policy_value / baseline

        epsilon = epsilon
        r_t_clipped = torch.clamp(r_t, 1 - epsilon, 1 + epsilon)


        policy_loss = -torch.min(r_t * advantage, r_t_clipped * advantage).mean()
        loss = loss + model.lambda_policy * policy_loss

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# 验证函数（用于选择最佳模型）
def validate_model(model, dataloader, device, adj_matrix, revin):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device).float()
            y = y.to(device).float()
            batch_size, seq_len, num_nodes, features = x.shape

            # Reshape -> [B*T, N, C]
            x = x.view(-1, num_nodes, features)
            x = revin(x, mode='norm')
            x = x.view(batch_size, seq_len, num_nodes, features)
            forecast = model(x, adj_matrix)

            forecast = forecast.reshape(-1, num_nodes, features)
            forecast = revin(forecast, mode='denorm')
            forecast = forecast.view(batch_size, seq_len, num_nodes, features)

            loss = F.l1_loss(forecast, y)
            total_loss += loss.item()
    return total_loss / len(dataloader)

# 测试函数（最终评估）
def test_model(model, dataloader, device, adj_matrix, revin, calculate_metrics):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device).float()
            y = y.to(device).float()
            batch_size, seq_len, num_nodes, features = x.shape
            # Reshape -> [B*T, N, C]
            x = x.view(-1, num_nodes, features)
            x = revin(x, mode='norm')
            x = x.view(batch_size, seq_len, num_nodes, features)
            forecast = model(x, adj_matrix)
            forecast = forecast.reshape(-1, num_nodes, features)
            forecast = revin(forecast, mode='denorm')
            forecast = forecast.view(batch_size, seq_len, num_nodes, features)
            all_preds.append(forecast.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    mae, rmse, mape = calculate_metrics(all_targets, all_preds)
    return mae, rmse, mape

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0, path='checkpoint.pth'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

# 主函数
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(r'D:\lsq\ST-GRPO-GCN\data\PEMS07\PEMS07.npz')
    pems08 = data["data"]
    traffic_data = pems08[:, :, 0]  # 提取(17856, 170)的流量数据

    # 完成聚类
    n_clusters = 5
    X = traffic_data.T[:, :, np.newaxis]
    km_dba = TimeSeriesKMeans(n_clusters=n_clusters, metric="dtw", max_iter=5, random_state=0)
    y_pred = km_dba.fit_predict(X)

    # 根据聚类结果创建不同的数据集和dataloader
    cluster_datasets = []

    for i in range(n_clusters):
        cluster_indices = np.where(y_pred == i)[0]
        cluster_data = traffic_data[:, cluster_indices, np.newaxis]  # 添加特征维度

        cluster_dataset = SpatiotemporalDataset(cluster_data, input_window=6, forecast_horizon=6)
        cluster_loader = DataLoader(cluster_dataset, batch_size=32, shuffle=False)
        cluster_datasets.append((cluster_indices, cluster_dataset))

    # 在循环遍历每个聚类之前确保已经加载了完整的邻接矩阵
    adj_matrix_df = pd.read_csv(r"D:\lsq\ST-GRPO-GCN\data\PEMS07\adj_mx.csv", header=None)
    full_adj_matrix = adj_matrix_df.values  # 转为 NumPy 数组
    all_metrics = []

    for i, (cluster_indices, cluster_dataset) in enumerate(cluster_datasets):
        print(f"Training and evaluating model for cluster {i + 1}/{len(cluster_datasets)}")
        # 数据划分
        train_sampler, val_sampler, test_sampler = train_val_test_split(cluster_dataset)

        train_loader = DataLoader(cluster_dataset, batch_size=32, sampler=train_sampler)
        val_loader = DataLoader(cluster_dataset, batch_size=32, sampler=val_sampler)
        test_loader = DataLoader(cluster_dataset, batch_size=32, sampler=test_sampler)


        print(f"Cluster {i} Nodes: {cluster_indices}")
        # 根据当前聚类的节点索引列表生成新的邻接矩阵
        new_adj_matrix = full_adj_matrix[cluster_indices, :][:, cluster_indices]
        # 可选：检查新邻接矩阵的形状是否与预期相符
        print(f"New adjacency matrix shape for cluster {i}: {new_adj_matrix.shape}")
        adj_matrix = torch.tensor(new_adj_matrix, dtype=torch.float32).to(device)
        # 定义模型
        model = DKGCM_Model(input_dim=1, hidden_dim=512, out_channels=1, num_nodes=len(cluster_indices),
                                     seq_len=6, adj_matrix=adj_matrix).to(device)
         # 定义优化器
        revin = RevIN(num_features=1).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        early_stopping = EarlyStopping(patience=20, verbose=True, path=f'checkpoint_{i}.pth')

        # 训练模型
        epochs = 150
        best_val_loss = float('inf')
        # 初始化 CosineAnnealingLR 调度器
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)  # T_max 是周期的长度

        train_losses = []
        vali_losses=[]
        for epoch in range(epochs):
            train_loss = train_model(model, train_loader, optimizer, device, adj_matrix, revin)
            val_loss = validate_model(model, val_loader, device, adj_matrix, revin)

            train_losses.append(train_loss)  # 将每个epoch的训练损失添加到列表中
            vali_losses.append(val_loss)
            print(f"Cluster {i}, Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            # 更新学习率
            scheduler.step()
            early_stopping(val_loss, model)
            if early_stopping.early_stop:
                print("Early stopping")
                break
        # 绘制训练损失曲线
        # plt.figure(figsize=(10, 5))
        # plt.plot(range(1, epochs + 1), train_losses, label='Train Loss')
        # plt.xlabel('Epochs')
        # plt.ylabel('Loss')
        # plt.title(f'Training Loss per Epoch for Cluster {i}')
        # plt.legend()
        # plt.show()

        # 加载最佳模型
        model.load_state_dict(torch.load(f'checkpoint_{i}.pth'))

        # 测试
        mae, rmse, mape = test_model(model, test_loader, device, adj_matrix, revin, calculate_metrics)
        all_metrics.append((mae, rmse, mape))
        print(f"Cluster {i}, MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.2f}%")

    avg_mae = np.mean([metrics[0] for metrics in all_metrics])
    avg_rmse = np.mean([metrics[1] for metrics in all_metrics])
    avg_mape = np.mean([metrics[2] for metrics in all_metrics])

    print(f"Average MAE: {avg_mae:.4f}, Average RMSE: {avg_rmse:.4f}, Average MAPE: {avg_mape:.2f}%")




if __name__ == "__main__":
    main()
