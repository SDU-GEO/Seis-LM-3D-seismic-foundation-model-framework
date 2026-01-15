import torch
import torch.nn as nn
import torch.nn.functional as F

# Expert module
class Expert(nn.Module):
    """ An MLP is a simple linear layer followed by a non-linearity i.e. each Expert """

    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 2 * n_embd),
            nn.ReLU(),
            nn.Linear(2 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Conv(nn.Module):
    """ 卷积结构的专家模型 """

    def __init__(self, n_embd, kernel_size=3, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_embd, 2 * n_embd, kernel_size, padding=1),  # 输入通道到2倍输出通道的卷积
            nn.ReLU(),
            nn.Conv1d(2 * n_embd, n_embd, kernel_size, padding=1),  # 2倍输出通道回到输入通道的卷积
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)
    

class ConvNetwork(nn.Module):
    def __init__(self, n_embd, kernel_size=3, dropout=0.1):
        super(ConvNetwork, self).__init__()
        self.conv_layers = nn.Sequential(
            # 第一层卷积层，保持特征维度不变
            nn.Conv1d(in_channels=n_embd, out_channels=n_embd*2, kernel_size=kernel_size, padding=1),  # kernel_size=3, padding=1 保证序列长度不变
            nn.ReLU(),
            # 第二层卷积层，保持特征维度不变
            nn.Conv1d(in_channels=n_embd*2, out_channels=n_embd*2, kernel_size=kernel_size, padding=1),
            nn.ReLU(),
            # 第三层卷积层，保持特征维度不变
            nn.Conv1d(in_channels=n_embd*2, out_channels=n_embd, kernel_size=kernel_size, padding=1),
            nn.ReLU(),
            # 可以继续增加卷积层
        )
    
    def forward(self, x):
        x = x.permute(0,2,1)
        output_tensor = self.conv_layers(x)
        output_tensor = output_tensor.permute(0,2,1)
        return output_tensor

    
#Changing the above to accomodate noisy to-k gating
class NoisyTopkRouter(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopkRouter, self).__init__()
        self.top_k = top_k
        #layer for router logits
        self.topkroute_linear = nn.Linear(n_embed, num_experts)
        self.noise_linear =nn.Linear(n_embed, num_experts)
        
        self.n_embed = n_embed

    
    def forward(self, mh_output):
        # mh_ouput is the output tensor from multihead self attention block
        # print(self.n_embed)     # 512
        # print(mh_output.shape) # [11200, 39, 8, 64])
        # exit(1)
        logits = self.topkroute_linear(mh_output)

        #Noise logits
        noise_logits = self.noise_linear(mh_output)

        #Adding scaled unit gaussian noise to the logits
        noise = torch.randn_like(logits)*F.softplus(noise_logits)
        noisy_logits = logits + noise

        top_k_logits, indices = noisy_logits.topk(self.top_k, dim=-1)
        zeros = torch.full_like(noisy_logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        router_output = F.softmax(sparse_logits, dim=-1)
        return router_output, indices


def test_NoisyTopkRouter():
    #Testing this out, again:
    num_experts = 8
    top_k = 2
    n_embd = 16

    mh_output = torch.randn(2, 4, n_embd)  # Example input
    noisy_top_k_gate = NoisyTopkRouter(n_embd, num_experts, top_k)
    gating_output, indices = noisy_top_k_gate(mh_output)
    print(gating_output.shape)
    print(gating_output)
    print(indices)
    #It works!! 


class SparseMoE(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(SparseMoE, self).__init__()
        self.router = NoisyTopkRouter(n_embed, num_experts, top_k)
        self.experts = nn.ModuleList([Expert(n_embed) for _ in range(num_experts)])
        self.top_k = top_k

    def forward(self, x):

        gating_output, indices = self.router(x)
        final_output = torch.zeros_like(x)

        # Reshape inputs for batch processing
        flat_x = x.view(-1, x.size(-1))

        B, L, _ = x.shape

        flat_gating_output = gating_output.view(-1, gating_output.size(-1))

        # Process each expert in parallel
        for i, expert in enumerate(self.experts):
            # Create a mask for the inputs where the current expert is in top-k
            expert_mask = (indices == i).any(dim=-1)
            flat_mask = expert_mask.view(-1)

            if flat_mask.any():
                # print(flat_x.shape)
                # print(flat_x[flat_mask].shape)
                # exit()
                expert_input = flat_x[flat_mask]
                expert_output = expert(expert_input)

                # Extract and apply gating scores
                gating_scores = flat_gating_output[flat_mask, i].unsqueeze(1)
                weighted_output = expert_output * gating_scores

                # Update final output additively by indexing and adding
                final_output[expert_mask] += weighted_output.squeeze(1)

        return final_output


def test_SparseMoE():
    #Let's test this out
    num_experts = 8
    top_k = 2
    n_embd = 16
    dropout=0.1

    mh_output = torch.randn(4, 8, n_embd)  # Example multi-head attention output
    sparse_moe = SparseMoE(n_embd, num_experts, top_k)
    final_output = sparse_moe(mh_output)
    print("Shape of the final output:", final_output.shape)



def kaiming_init_weights(m):
    if isinstance (m, (nn.Linear)): 
        torch.nn.init.kaiming_normal_(m.weight)

# model = SparseMoELanguageModel()
# model.apply(kaiming_init_weights)


class MoeAttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, num_experts=2, top_k=2,
                 d_values=None):
        super(MoeAttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

        self.smoe = SparseMoE(d_model, num_experts, top_k)
        self.ln = nn.LayerNorm(d_model)
        self.conv = ConvNetwork(d_model)

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask,
            tau=tau,
            delta=delta
        )

        out = out.view(B, L, -1)
        out = out + self.smoe(out) # [2800,39,512]

        out = self.out_projection(out)
        
        # print(out.shape)
        out = self.conv(out)
        # print(out.shape)
        # exit(1)

        return out, attn