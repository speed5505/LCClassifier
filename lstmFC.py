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
        # x shape: (batch_size, seq_len, embedding_dim)
        x = self.embedding(x)  # Convert token indices to embeddings
        batch_size, seq_len, _ = x.size()
        
        h = torch.zeros(batch_size, self.h_linear.in_features).to(x.device)  # Initial hidden state
        c = torch.zeros(batch_size, self.h_linear.in_features).to(x.device)  # Initial cell state
        last_h = torch.zeros(batch_size, self.h_linear.in_features).to(x.device)  # To store last hidden state for each sequence

        for t in range(seq_len):
            xt = x[:, t, :]  # Get the t-th time step input
            gates = self.x_linear(xt) + self.h_linear(h)  # Compute gates
            i, f, o, g = gates.chunk(4, dim=1)  # Input gate, Forget gate, Output gate, Candidate cell state
            i = torch.sigmoid(i)
            f = torch.sigmoid(f)
            o = torch.sigmoid(o)
            g = torch.tanh(g)
            c = f * c + i * g  # Update cell state
            h = o * torch.tanh(c)  # Update hidden state

            # Only update last_h for sequences that haven't ended yet
            mask = (t < lengths).float().unsqueeze(1).to(x.device)
            last_h = mask * h + (1 - mask) * last_h

        last_h = self.dropout(last_h)
        output = self.fc(last_h)
        return output
    
