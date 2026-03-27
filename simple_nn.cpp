#include <vector>
#include <iostream>
#include <cmath>
#include <random>
#include <algorithm>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <Eigen/Dense>

using namespace std;
namespace py = pybind11;

// c++ -O3 -Wall -shared -std=c++11 -fPIC $(python3 -m pybind11 --includes) simple_nn.cpp -o simple_nn$(python3-config --extension-suffix)
// c++ -O3 -Wall -shared -std=c++11 -fPIC $(python3 -m pybind11 --includes) -I/usr/include/eigen3 simple_nn.cpp -o simple_nn$(python3-config --extension-suffix)

#define data_t vector<pair<vector<double>, size_t>>

// ****** HELPER FUNCTIONS ******
double sigmoid(double n) {
    return 1.0 / (1.0 + exp(-n));
}

double sigmoidDerivative(double activation) {
    return activation * (1.0 - activation);
}

Eigen::VectorXd softMax(Eigen::VectorXd input) {
    Eigen::VectorXd exps = input.unaryExpr([](double x) { return exp(x); });
    double total = exps.sum();
    return exps.unaryExpr([&](double x) { return x / total; });
}

// ****** CLASSES ******
class NeuralNetwork {
    public:
        size_t numLayers;
        vector<size_t> layer_sizes;
        vector<Eigen::MatrixXd> weight_matrices; // first vector is weights for node 0 of next layer
        vector<Eigen::VectorXd> activations, values, deltas, biases;
        
        // result of testing
        double totalError;
        vector<Eigen::VectorXd> predicted_outputs;
        vector<size_t> predicted_labels;
        size_t correct_class = 0, wrong_class = 0;

        vector<size_t> getPredictedLabels() {
            return predicted_labels;
        }

        vector<Eigen::VectorXd> getPredictedOutputs() {
            return predicted_outputs;
        }

        double getAcc() {
            return ((double)correct_class) / (double)(correct_class + wrong_class);
        }

        void train(data_t& data, size_t epochs, double lr) {
            for (size_t i = 0; i < epochs; i++) {
                double epoch_loss = 0.0;
                for (auto &d : data) {
                    propagateForward(d.first);
                    epoch_loss += -log(activations[numLayers-1][d.second] + 1e-10);  // cross-entropy loss
                    propagateBackwards(d.second, lr);
                }
                // if (i % 10 == 0) cout << "Epoch " << i << " loss: " << (epoch_loss / data.size()) << '\n';
            }
        }

        void test(data_t& data) {
            predicted_outputs.clear();
            predicted_labels.clear();
            predicted_outputs.reserve(data.size());
            predicted_labels.reserve(data.size());
            correct_class = 0, wrong_class = 0;
            
            for (auto &d : data) {
                propagateForward(d.first);

                // save results for later analysis
                Eigen::Index indexActual;
                activations[numLayers - 1].maxCoeff(&indexActual);
                predicted_labels.push_back((size_t)indexActual);
                predicted_outputs.push_back(activations[numLayers-1]);
                size_t indexExpected = d.second;

                // compare expected to actual
                if ((size_t)indexActual == indexExpected) correct_class += 1;
                else wrong_class += 1;
            }
            
            // double accuracy = ((double)correct_class) / (double)(correct_class + wrong_class);
            // cout << "correct " << correct_class << " | wrong " << wrong_class << " | accuracy " << accuracy << '\n';
        }

        void propagateForward(vector<double>& input) {
            activations[0] = Eigen::Map<Eigen::VectorXd>(input.data(), input.size());

            // start from second layer (already know values for input)
            // calculate value for all nodes in this layer (except bias node)
            for (size_t n = 1; n < numLayers - 1; n++) {
                values[n] = weight_matrices[n-1] * activations[n-1] + biases[n];
                activations[n] = values[n].unaryExpr([](double x) { return sigmoid(x); });
            }

            // do softmax for last layer instead of sigmoid
            values[numLayers - 1] = (weight_matrices[numLayers - 2] * activations[numLayers - 2]) + biases[numLayers - 1];  
            activations[numLayers - 1] = softMax(values[numLayers - 1]);
        }

        // vector of expected values and learning rate
        // loss function l = sum (a_i^L - t_i)^2
        // delta l / delta a^L_i = 2(a^L_i - t_i)
        void propagateBackwards(size_t expected, double lr) {
            // set error for last layer (cross entropy)
            deltas[numLayers - 1] = activations[numLayers - 1];
            deltas[numLayers - 1][expected] -= 1.0;  // Modify deltas, not activations
            
            // find delta for each activation function (skip input layer)
            for (size_t n = numLayers - 2; n > 0; n--) {
                deltas[n] = weight_matrices[n].transpose() * deltas[n + 1];
                deltas[n] = (activations[n].unaryExpr(&sigmoidDerivative)).array() * deltas[n].array();
            }

            // find delta for weights and update them (skip last layer)
            for (size_t n = 0; n < numLayers - 1; n++){
                Eigen::MatrixXd dw = deltas[n+1] * activations[n].transpose() * lr;
                weight_matrices[n] = weight_matrices[n] - dw;
                biases[n] = biases[n].array() - (deltas[n].array() * lr);
            }
        }

        // input vector has size of each layer, first item is input (features), last is output (classes)
        NeuralNetwork(vector<size_t> layerSizes) {
            this->numLayers = layerSizes.size();
            this->layer_sizes = layerSizes;
            if (this->numLayers < 2) throw runtime_error("need at least 2 layers (input and output)");

            mt19937_64 rng;
            rng.seed(time(NULL));
            weight_matrices.reserve(numLayers - 1); // first vector is weights for node 0 of next layer
            activations.reserve(numLayers), values.reserve(numLayers), deltas.reserve(numLayers), biases.reserve(numLayers);

            // make layers
            for (size_t i = 0; i < this->numLayers - 1; i++) {
                addLayer(layer_sizes[i], layer_sizes[i + 1], rng, i);
            }
            addLayer(layer_sizes[this->numLayers - 1], 0, rng, numLayers - 1);
        }

        void addLayer(size_t size_curr, size_t size_next, mt19937_64& rng, size_t index) {
            double he_init = sqrt(2.0 / double(size_curr));
            std::normal_distribution<double> dist(0.0, he_init);

            activations.push_back(Eigen::VectorXd(size_curr).setOnes());
            deltas.push_back(Eigen::VectorXd(size_curr).setZero());
            values.push_back(Eigen::VectorXd(size_curr).setZero());
            biases.push_back(Eigen::VectorXd(size_curr).setZero());
            weight_matrices.push_back(Eigen::MatrixXd(size_next, size_curr));

            // Initialize weights and biases
            for (size_t k = 0; k < size_next; k++) {
                for (size_t j = 0; j < size_curr; j++) {
                    weight_matrices[index](k, j) = dist(rng);
                }
            }

            for (size_t j = 0; j < size_curr; j++) {
                biases[index](j) = dist(rng);
            }
        }

        void print() {
            cout << "\n---------- Neural Network ----------\n";
            for (size_t l = 0; l < numLayers; l++) {
                cout << "***** Layer " << l << "\n";
                cout << "Activations | " << activations[l] << '\n';
                cout << "Weights | " << weight_matrices[l] << '\n';
            }
            cout << "---------- Final Output ----------\n";
            cout << activations[numLayers-1] << '\n';
        }
};

PYBIND11_MODULE(simple_nn, m) {
    py::class_<NeuralNetwork>(m, "NeuralNetwork")
        .def(py::init<vector<size_t>>())
        .def("getAcc", &NeuralNetwork::getAcc)
        .def("getPredictedLabels", &NeuralNetwork::getPredictedLabels)
        .def("getPredictedOutputs", &NeuralNetwork::getPredictedOutputs)
        .def("print", &NeuralNetwork::print)
        .def("train", &NeuralNetwork::train)
        .def("test", &NeuralNetwork::test)
        .def("propagateForward", &NeuralNetwork::propagateForward)
        .def("propagateBackwards", &NeuralNetwork::propagateBackwards);
};
