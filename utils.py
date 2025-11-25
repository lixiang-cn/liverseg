def load_net(net_name):
    if net_name == 'Network': 
        from net.Network import Network
        from loss.CodebookLoss_constrant import CodebookLoss
        net = Network()
        loss = CodebookLoss() 
    else:
        raise ValueError(f'{net_name} is an unknown network!')
    return net, loss

