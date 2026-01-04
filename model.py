import torch
import torch.nn as nn
import torchvision.models as models
import math


class EncoderCNN(nn.Module):
    def __init__(self, embed_size, train_CNN=False):
        super(EncoderCNN, self).__init__()
        resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        self.embed = nn.Linear(2048, embed_size)
        self.relu = nn.ReLU()
        self.train_CNN = train_CNN

    def forward(self, images):
        with torch.set_grad_enabled(self.train_CNN):
            features = self.resnet(images)
        features = features.permute(0, 2, 3, 1)
        features = features.view(features.size(0), -1, features.size(3))
        features = self.embed(features)
        return self.relu(features)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class DecoderTransformer(nn.Module):
    def __init__(self, embed_size, vocab_size, num_heads, num_layers, max_len=100):
        super(DecoderTransformer, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.pos_encoder = PositionalEncoding(embed_size, max_len)
        decoder_layer = nn.TransformerDecoderLayer(d_model=embed_size, nhead=num_heads)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.linear = nn.Linear(embed_size, vocab_size)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, features, captions):
        embeddings = self.embed(captions) * math.sqrt(features.size(-1))
        embeddings = embeddings.permute(1, 0, 2)
        features = features.permute(1, 0, 2)
        embeddings = self.pos_encoder(embeddings)
        tgt_mask = self.generate_square_subsequent_mask(embeddings.size(0)).to(features.device)
        outputs = self.transformer_decoder(tgt=embeddings, memory=features, tgt_mask=tgt_mask)
        outputs = self.linear(outputs)
        return outputs.permute(1, 0, 2)

    def caption_image(self, image_features, vocabulary, max_length=20):
        # We assume vocabulary is a simple object with stoi/itos
        start_token = vocabulary.stoi["<SOS>"]
        generated = torch.tensor([start_token]).unsqueeze(1).to(image_features.device)
        image_features = image_features.permute(1, 0, 2)

        result_caption = []
        for _ in range(max_length):
            tgt_emb = self.embed(generated) * math.sqrt(image_features.size(-1))
            tgt_emb = tgt_emb.permute(1, 0, 2)
            tgt_emb = self.pos_encoder(tgt_emb)
            mask = self.generate_square_subsequent_mask(tgt_emb.size(0)).to(image_features.device)
            out = self.transformer_decoder(tgt=tgt_emb, memory=image_features, tgt_mask=mask)
            last_token_out = out[-1, :, :]
            predicted_id = self.linear(last_token_out).argmax(1).item()

            word = vocabulary.itos[predicted_id]
            result_caption.append(word)
            if word == "<EOS>": break

            next_token = torch.tensor([predicted_id]).unsqueeze(1).to(image_features.device)
            generated = torch.cat((generated, next_token), dim=1)
        return result_caption


class ImageCaptionModel(nn.Module):
    def __init__(self, embed_size, vocab_size, num_heads, num_layers, train_CNN=False):
        super(ImageCaptionModel, self).__init__()
        self.encoder = EncoderCNN(embed_size, train_CNN)
        self.decoder = DecoderTransformer(embed_size, vocab_size, num_heads, num_layers)

    def caption_image(self, image, vocabulary, max_length=20):
        self.eval()
        with torch.no_grad():
            features = self.encoder(image.unsqueeze(0))
            return self.decoder.caption_image(features, vocabulary, max_length)
