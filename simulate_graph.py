import chess
from chessgnn.graph_representation import board_to_graph
import numpy as np

fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5"
board = chess.Board(fen)
graph = board_to_graph(board)

nodes = graph.node_features.numpy()
edge_idx = graph.edge_index.numpy()
edge_feats = graph.edge_features.numpy()

out = []
out.append("# Ban co minh hoa (Midgame)")
out.append("```\n" + str(board) + "\n```")
out.append(f"FEN: `{fen}`\n")
out.append("## 1. Node Features (23-dim)")
out.append("Chi hien thi cac o co quan co:")
out.append(f"Kich thuoc tensor: `{nodes.shape}`\n")
out.append("| Ô cờ | Quân | Đen/Trắng | Loại Quân (P N B R Q K) | Trắng | Đen | Trống | Rank | File | Rank Ctr | File Ctr |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")

# nodes columns:
# 0-5: piece type
# 6: is_white
# 7: is_black
# 8: is_empty
# 9: rank
# 10: file
# 11: rank central
# 12: file central

for sq in chess.SQUARES:
    piece = board.piece_at(sq)
    if piece:
        name = chess.square_name(sq)
        feat = nodes[sq]
        piece_onehot = [int(feat[i]) for i in range(6)]
        w = int(feat[6])
        b = int(feat[7])
        emp = int(feat[8])
        r = feat[9]
        f = feat[10]
        rc = feat[11]
        fc = feat[12]
        
        piece_str = piece.symbol()
        onehot_str = "".join(map(str, piece_onehot))
        out.append(f"| {name} | {piece_str} | {'Trắng' if w else 'Đen'} | `{onehot_str}` | {w} | {b} | {emp} | {r:.2f} | {f:.2f} | {rc:.2f} | {fc:.2f} |")

out.append("\n## 2. Edge Features (8-dim)")
out.append("Chỉ liệt kê một số cạnh tiêu biểu (Nước đi hợp lệ) để tránh quá dài.")
out.append(f"Kích thước tensor: `{edge_idx.shape}`, feature: `{edge_feats.shape}`\n")
out.append("| Cạnh (Từ -> Đến) | Legal | Capture | Cap Val | In Check | Mov Val | dRank | dFile | Manhattan |")
out.append("|---|---|---|---|---|---|---|---|---|")

for i in range(min(edge_idx.shape[1], 30)):
    src = edge_idx[0, i]
    dst = edge_idx[1, i]
    feat = edge_feats[i]
    
    src_name = chess.square_name(src)
    dst_name = chess.square_name(dst)
    
    legal = int(feat[0])
    cap = int(feat[1])
    capval = feat[2]
    check = int(feat[3])
    movval = feat[4]
    dr = feat[5]
    df = feat[6]
    manhat = feat[7]
    
    out.append(f"| {src_name} -> {dst_name} | {legal} | {cap} | {capval:.2f} | {check} | {movval:.2f} | {dr:.2f} | {df:.2f} | {manhat:.2f} |")

if edge_idx.shape[1] > 30:
    out.append(f"| ... | | | | | | | | |")
    out.append(f"*(Đã bỏ qua hiển thị {edge_idx.shape[1] - 30} cạnh hợp lệ khác...)*")

with open(r"C:\Users\maihu\.gemini\antigravity\brain\89170bd6-4767-451b-8779-78e8faac3026\graph_simulation.md", "w", encoding="utf-8") as file:
    file.write("\n".join(out))
