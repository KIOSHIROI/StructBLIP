def print_trainable_parameters(model):
    trainable_params = 0
    all_params = 0
    for name, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    trainable_ratio = trainable_params / all_params if all_params > 0 else 0
    print(f"模型可训练参数: {trainable_params:,} ({trainable_ratio:.2%})")
    print(f"总参数: {all_params:,}")
    return trainable_params, all_params

def print_trainable_parameters_with_graph_encoder(model, graph_encoder):
    trainable_params = 0
    all_params = 0
    trainable_params, all_params = print_trainable_parameters(model)
    for name, param in graph_encoder.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    trainable_ratio = trainable_params / all_params if all_params > 0 else 0
    print(f"可训练参数（含图编码器）: {trainable_params:,} ({trainable_ratio:.2%})")
    print(f"总参数（含图编码器）: {all_params:,}")

    