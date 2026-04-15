import torch
from torch.nn import functional as F
import tiktoken
import sys

# Import your custom GPT2 class
from model import GPT2

def main():
    max_new_tokens = 30        # How many new tokens to generate per prompt
    top_k = 20                  # Top-k sampling parameter
    
    # Auto-detect hardware for faster inference
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[*] Using device: {device}")

    # Load Model and Tokenizer
    print("[*] Loading GPT-2 model (this may take a moment)...")
    model = GPT2.from_pretrained('gpt2')
    model.to(device)
    model.eval()                                # Set model to evaluation mode

    encoding = tiktoken.get_encoding('gpt2')
    print("[*] Model loaded successfully!\n")
    print("-" * 50)
    print("Interactive GPT-2 CLI")
    print("Type 'quit' or 'exit' to stop the program. Press Ctrl+C to force quit.")
    print("-" * 50)

    # Interactive Loop
    while True:
        try:
            user_input = input("\nEnter prompt > ")

            if user_input.strip().lower() in ['quit', 'exit']:
                print("Exiting CLI...")
                break
            
            if not user_input.strip():
                continue

            prompt = "<|system|> \n You are a helpful, intelligent, and concise AI assistant. \n You answer clearly, accurately, and step-by-step when needed. \n\n <|user|> \n ", user_input, "\n\n <|assistant|>"
            tokens = encoding.encode(prompt)

            #tokens = encoding.encode(prompt)

            tokens = torch.tensor(tokens, dtype=torch.long, device=device)
            
            x = tokens.unsqueeze(0)
            target_length = x.size(1) + max_new_tokens

            while x.size(1) < target_length:
                with torch.no_grad():
                    logits, loss = model(x)
                    
                    logits = logits[:, -1, :]
                    
                    probabilities = F.softmax(logits, dim=-1)
                    
                    topK_probs, topK_indices = torch.topk(probabilities, top_k, dim=-1)
                    
                    ix = torch.multinomial(topK_probs, 1)
                    
                    xcol = torch.gather(topK_indices, -1, ix)
                    
                    x = torch.cat((x, xcol), dim=1)

            output_tokens = x[0].tolist()
            decoded_output = encoding.decode(output_tokens)
            
            print(f"\n[Model Output]:\n{decoded_output}")

        except KeyboardInterrupt:
            print("\nExiting CLI...")
            break
        except Exception as e:
            print(f"\n[!] An error occurred: {e}")

if __name__ == "__main__":
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        
    main()