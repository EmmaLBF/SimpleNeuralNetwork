import random
import math
import simple_nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def evaluate(params, train_data, test_data):
    lr = params['lr']
    epochs = params['epochs']
    num_layers = params['num_layers']
    layer_size = params['layer_size']
    
    try:
        layer_sizes = [layer_size] * num_layers
        layer_sizes.insert(0, params['features'])
        layer_sizes.append(params['classes'])
        nn = simple_nn.NeuralNetwork(layer_sizes)
        nn.train(train_data, epochs, lr)
        nn.test(test_data)
        accuracy = nn.getAcc()
        return accuracy
    except Exception as e:
        print(f"Error running NN: {e}")
        return 0.0

def neighbor(params):
    p = params.copy()
    p['lr'] *= 10 ** random.uniform(-0.3, 0.3)
    p['lr'] = max(1e-4, min(p['lr'], 0.5))
    
    if random.random() < 0.5:
        p['epochs'] = max(50, min(5000, int(p['epochs'] + random.gauss(0, 300))))
    
    if random.random() < 0.4:
        p['num_layers'] = max(1, min(5, p['num_layers'] + random.choice([-1, 0, 1])))
    
    if random.random() < 0.6:
        p['layer_size'] = max(2, min(50, int(p['layer_size'] + random.gauss(0, 5))))
    
    return p

def simulated_annealing(num_classes, num_features, train_data, test_data, init_params=None, T0=1.0, alpha=0.95, iters_per_T=5, n_steps=30):

    if init_params is None:
        init_params = {'lr': 0.01, 'epochs': 500, 'num_layers': 2, 'layer_size': 5, 'classes': num_classes, 'features': num_features}
    
    best = init_params
    best_score = evaluate(best, train_data, test_data)
    cur, cur_score = best, best_score
    T = T0
    
    print(f"Initial: {init_params} -> accuracy {best_score:.4f}\n")
    
    for step in range(n_steps):
        for _ in range(iters_per_T):
            cand = neighbor(cur)
            cand_score = evaluate(cand, train_data, test_data)
            
            delta = cur_score - cand_score  # negative delta = improvement
            if cand_score > cur_score or random.random() < math.exp(-delta / T):
                cur, cur_score = cand, cand_score
                
                if cand_score > best_score:
                    best, best_score = cand, cand_score
                    print(f"NEW BEST: {best} -> {best_score:.4f}")
                    if best_score == 1.0:
                        return best, best_score
        
        T *= alpha
        print(f"Step {step:02d} | T={T:.4f} | best_acc={best_score:.4f} | cur_acc={cur_score:.4f}")
    
    return best, best_score

# LOG REG

def neighbor_lr(params):
    p = params.copy()
    logC = math.log10(p['C'])
    logC += random.gauss(0, 0.5)
    p['C'] = 10 ** logC
    p['C'] = max(1e-4, min(p['C'], 1e4))
    
    if random.random() < 0.5:
        p['max_iter'] = max(100, min(1000, int(p['max_iter'] + random.gauss(0, 300))))
    
    return p

def simulated_annealing_lr(train_data, val_data, init_params=None, T0=1.0, alpha=0.95, iters_per_T=5, n_steps=10):

    train_X, train_y = zip(*train_data)
    val_X, val_y = zip(*val_data)

    if init_params is None:
        init_params = {'C': 1, 'max_iter': 500}
    
    best = init_params

    model = LogisticRegression(C=init_params['C'], max_iter=init_params['max_iter'], solver='lbfgs', random_state=42)
    model.fit(train_X, train_y)
    y_pred_lr = model.predict(val_X)
    best_score = accuracy_score(val_y, y_pred_lr)
    cur, cur_score = best, best_score
    T = T0
    
    print(f"Initial: {init_params} -> accuracy {best_score:.4f}\n")
    
    for step in range(n_steps):
        for _ in range(iters_per_T):
            cand = neighbor_lr(cur)
            model = LogisticRegression(C=cand['C'], max_iter=cand['max_iter'], solver='lbfgs', random_state=42)
            model.fit(train_X, train_y)
            y_pred_lr = model.predict(val_X)
            cand_score = accuracy_score(val_y, y_pred_lr)
            
            delta = cur_score - cand_score  # negative delta = improvement
            if cand_score > cur_score or random.random() < math.exp(-delta / T):
                cur, cur_score = cand, cand_score
                
                if cand_score > best_score:
                    best, best_score = cand, cand_score
                    print(f"NEW BEST: {best} -> {best_score:.4f}")
                    if best_score == 1.0:
                        return best, best_score
        
        T *= alpha
        print(f"Step {step:02d} | T={T:.4f} | best_acc={best_score:.4f} | cur_acc={cur_score:.4f}")
    
    return best, best_score