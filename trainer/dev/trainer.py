import time 
import torch
from torch.optim import AdamW
from tqdm.auto import tqdm
import time
import torch.nn.functional as F  # 加 F fo
import torch.amp as amp
from torch.utils.tensorboard import SummaryWriter

local_time = time.localtime(time.time())
formatted_time = time.strftime('%Y%m%d%H%M%S', local_time)
class Trainer:
    def __init__(self, model, graph_encoder, dataloader, cfg, device):
        self.model = model
        self.graph_encoder = graph_encoder
        self.dataloader = dataloader
        self.cfg = cfg
        self.device = device
        self.optimizer = AdamW(list(model.parameters()) + list(graph_encoder.parameters()), 
                                lr=cfg["trainer"]["lr"]*accumulation_steps)
        self.n_epochs = cfg["trainer"]["n_epochs"]
        self.scaler = amp.GradScaler(enabled=True)
        self.writer = SummaryWriter(f'logs/exp_{formatted_time}')
    def train(self):
        for epoch in range(self.n_epochs):
            self.model.train()
            batch_bar = tqdm(self.dataloader, desc=f"Epoch {epoch}", unit="batch")
            for batch_idx, batch in enumerate(batch_bar):
                images = batch["image"].to(self.device)
                questions = batch["question"]
                answers = batch["answer"]
                if self.cfg["train"]["use_graph_encoder"]:
                    graphs = batch["graph_data"]
                    if self.cfg["train"]["use_l_graph_neg"]:
                        neg_graphs = batch["neg_graph_data"]  # 加负graphs
                with amp.autocast(device_type="cuda", enabled=(self.device.type.startswith("cuda")), dtype=torch.bfloat16):
                    vision_feats = self.model.visual_encoder(images)
                    image_atts = torch.ones(vision_feats.size()[:-1], dtype=torch.long).to(self.device)

                    qformer_out = self.model.Qformer.bert(
                        encoder_hidden_states=vision_feats,
                        query_embeds=self.model.query_tokens,
                        encoder_attention_mask=image_atts,
                        return_dict=True
                    )
                    lora_feat_cls = qformer_out.last_hidden_state[:, 0, :]  # [B, hidden_dim]

                graph_feats_list = []
                neg_graph_feats_list = []
                if self.cfg["trainer"]["use_graph_encoder"]:
                    for g_data in graphs:
                        if g_data is None:
                            graph_feats_list.append(torch.zeros((1, lora_feat_cls.size(-1)), device=self.device))
                            continue
                        g_data_gpu = g_data.to(self.device)

                        if g_data_gpu.x.size(0) == 0:
                            # 🔥 确保零向量的形状是 [D_feature]，而不是 [1, D_feature]
                            zero_vec = torch.zeros(lora_feat_cls.size(-1), device=self.device, dtype=lora_feat_cls.dtype)
                            out_gpu = zero_vec
                        else:
                            # graph_encoder 返回 [D_feature]
                            out_gpu = self.graph_encoder(g_data_gpu)
                        graph_feats_list.append(out_gpu.unsqueeze(0))
                        del g_data_gpu
                    graph_feat = torch.cat(graph_feats_list, dim=0)
                    if self.cfg["trainer"]["use_l_graph"]:
                        if self.cfg["train"]["l_graph_type"].lower() != "mse":
                            print("Use default MSE.")
                        l_graph = torch.mean((lora_feat_cls - graph_feat) ** 2)
       
                    if self.cfg["trainer"]["use_l_graph_neg"]:
                        for neg_g_data in neg_graphs:
                            if neg_g_data is None:
                                neg_graph_feats_list.append(torch.zeros((1, lora_feat_cls.size(-1)), device=device))
                                continue
                            neg_g_data_gpu = neg_g_data.to(device)
                            out_neg = self.graph_encoder(neg_g_data_gpu).to(dtype=torch.bfloat16).to(device)
                            neg_graph_feats_list.append(out_neg.unsqueeze(0).to(device))
                            del neg_g_data_gpu
                        neg_graph_feat = torch.cat(neg_graph_feats_list, dim=0)


                        if self.cfg['trainer']["l_neg_type"].lower() != "bce":
                            print(f"{self.cfg['trainer']['l_neg_type']} is invalid, use BCE default." )  
                        # 加 L_graph_neg (BCE 对比)
                        sim_pos = F.cosine_similarity(lora_feat_cls, graph_feat, dim=1)  # [B]
                        sim_neg = F.cosine_similarity(lora_feat_cls, neg_graph_feat, dim=1)  # [B]
                        l_graph_neg = F.binary_cross_entropy_with_logits(sim_pos - sim_neg, torch.ones_like(sim_pos))


                # 3) 在 GPU/autocast 中计算主损失
                with amp.autocast(device_type="cuda", enabled=(self.device.type.startswith("cuda")), dtype=torch.bfloat16):
                    outputs = self.model({"image": images, "text_input": questions, "text_output": answers})
                    main_loss = outputs.get("loss")
                    
                    loss = 0
                    loss += main_loss

                if self.cfg["trainer"]["use_graph_encoder"]:
                    if self.cfg["trainer"]["use_l_graph"]:
                        loss += self.cfg["trainer"]["lambda_g"] * l_graph
                    if self.cfg["trainer"]["use_l_graph_neg"]:
                        loss += self.cfg["trainer"]["lambda_n"] * l_graph_neg
                
                loss = loss / accumulation_steps
                self.scaler.scale(loss).backward()
                # backward / step
                if (batch_idx + 1) % accumulation_steps == 0 or batch_idx == len(self.dataloader)-1:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + list(self.graph_encoder.parameters()), max_norm=1.0) 
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()

                del images, questions, answers, graphs, batch
                import gc 
                gc.collect() 
                torch.cuda.empty_cache()

                batch_bar.set_postfix(loss=f"{loss.item():.4f}")
                loss_scalars = {'total_loss': loss.item()}
                loss_scalars["main_loss"] = main_loss.item() / accumulation_steps
                if self.cfg['trainer']["use_graph_encoder"]:
                    if self.cfg["train"]["use_l_graph"]:
                        loss_scalars["l_graph"] = l_graph.item() / accumulation_steps
                    if self.cfg["train"]["use_l_graph_neg"]:
                        loss_scalars["l_graph_neg"] = l_graph_neg.item() / accumulation_steps

                self.writer.add_scalars('Loss', loss_scalars, epoch * len(self.dataloader) + batch_idx)

            # 每 epoch 保存一次简单 checkpoint（可按需修改）
            # 将时间戳转换为本地时间

            ckpt_dir = f"checkpoint_glora_epoch_{epoch}_{formatted_time}"
            os.makedirs(ckpt_dir, exist_ok=True)
            self.model.Qformer.save_pretrained(ckpt_dir)
            torch.save(self.graph_encoder.state_dict(), os.path.join(ckpt_dir, 'graph_encoder.pth'))
            print(f"Saved checkpoint {ckpt_dir}")

            