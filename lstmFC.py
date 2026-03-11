import torch
import torch.nn as nn

"""
LSTM + Fully Connected (FC) model for sequence classification.
The model consists of an LSTM layer followed by dropout, then a fully connected layer with sigmoid multiclass loss.
"""
class LSTMFC(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, output_dim, embedding_matrix, num_layers=1, dropout=0.75):
        super().__init__()

        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=True, padding_idx=0)

        # Input to hidden
        self.x_linear = nn.Linear(embedding_dim, 4 * hidden_dim)
        nn.init.xavier_uniform_(self.x_linear.weight)

        # Hidden to hidden
        self.h_linear = nn.Linear(hidden_dim, 4 * hidden_dim)
        nn.init.xavier_uniform_(self.h_linear.weight)

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Hidden to output
        self.fc = nn.Linear(hidden_dim, output_dim)
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x, lengths):
            x = self.embedding(x)
            # Get dynamic batch size from the input tensor
            batch_size, seq_len, _ = x.size()
            
            # Initialize states based on the batch_size of the input
            h = torch.zeros(batch_size, self.h_linear.in_features).to(x.device)
            c = torch.zeros(batch_size, self.h_linear.in_features).to(x.device)
            last_h = torch.zeros(batch_size, self.h_linear.in_features).to(x.device)

            for t in range(seq_len):
                xt = x[:, t, :]
                gates = self.x_linear(xt) + self.h_linear(h)
                i, f, o, g = gates.chunk(4, dim=1)
                i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
                g = torch.tanh(g)
                c = f * c + i * g
                h = o * torch.tanh(c)

                # Keep only the last state for each sequence based on its length
                mask = (t < lengths).float().unsqueeze(1).to(x.device)
                last_h = mask * h + (1 - mask) * last_h

            last_h = self.dropout(last_h)
            output = self.fc(last_h)
            return output
    
