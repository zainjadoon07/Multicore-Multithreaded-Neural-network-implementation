#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <pthread.h>
#include <unistd.h>
#include <sys/wait.h>
#include <cstring>
#include <iomanip>
#include <semaphore.h>

using namespace std;

// Structure to pass data to threads
struct ThreadData {
    int neuron_id;
    vector<double> inputs;
    vector<double> weights;
    double result;
};

pthread_mutex_t result_mutex;

// Thread function for neuron computation
void* neuron_compute(void* arg) {
    ThreadData* data = (ThreadData*)arg;

    double sum = 0.0;
    for (size_t i = 0; i < data->inputs.size(); i++) {
        sum += data->inputs[i] * data->weights[i];
    }

    pthread_mutex_lock(&result_mutex);
    data->result = sum;
    pthread_mutex_unlock(&result_mutex);

    pthread_exit(nullptr);
}

// Function to parse a line of weights
vector<double> parse_line(const string& line) {
    vector<double> values;
    stringstream ss(line);
    string token;
    while (getline(ss, token, ',')) {
        size_t start = token.find_first_not_of(" \t");
        size_t end = token.find_last_not_of(" \t");
        if (start != string::npos && end != string::npos) {
            values.push_back(stod(token.substr(start, end - start + 1)));
        }
    }
    return values;
}

// Input Layer Process
void input_layer_process(int pipe_out, vector<double> initial_inputs,
    vector<vector<double>>& all_weights, int neurons_per_layer) {
    cout << "[INPUT LAYER PROCESS] PID: " << getpid() << endl;
    cout << "Initial inputs: ";
    for (double val : initial_inputs) {
        cout << fixed << setprecision(2) << val << " ";
    }
    cout << endl;

    vector<double> outputs(neurons_per_layer);

    for (int out_neuron = 0; out_neuron < neurons_per_layer; out_neuron++) {
        double sum = 0.0;
        for (int in_neuron = 0; in_neuron < initial_inputs.size(); in_neuron++) {
            sum += initial_inputs[in_neuron] * all_weights[in_neuron][out_neuron];
        }
        outputs[out_neuron] = sum;
    }

    cout << "[INPUT LAYER] Sending " << outputs.size() << " values to next layer: ";
    for (double val : outputs) {
        cout << fixed << setprecision(4) << val << " ";
    }
    cout << "\n" << endl;

    int count = outputs.size();
    write(pipe_out, &count, sizeof(int));
    write(pipe_out, outputs.data(), count * sizeof(double));
    close(pipe_out);
}

// Hidden Layer Process
void hidden_layer_process(int pipe_in, int pipe_out, int layer_num,
    int neurons_per_layer, vector<vector<double>>& layer_weights) {
    cout << "[HIDDEN LAYER " << layer_num << " PROCESS] PID: " << getpid() << endl;

    int input_count;
    read(pipe_in, &input_count, sizeof(int));
    vector<double> inputs(input_count);
    read(pipe_in, inputs.data(), input_count * sizeof(double));
    close(pipe_in);

    cout << "Received " << input_count << " inputs: ";
    for (double val : inputs) cout << fixed << setprecision(4) << val << " ";
    cout << endl;

    pthread_mutex_init(&result_mutex, nullptr);

    vector<pthread_t> threads(neurons_per_layer);
    vector<ThreadData> thread_data(neurons_per_layer);
    vector<double> outputs(neurons_per_layer);

    for (int i = 0; i < neurons_per_layer; i++) {
        thread_data[i].neuron_id = i;
        thread_data[i].inputs = inputs;
        thread_data[i].weights = layer_weights[i];

        pthread_create(&threads[i], nullptr, neuron_compute, &thread_data[i]);
    }

    for (int i = 0; i < neurons_per_layer; i++) {
        pthread_join(threads[i], nullptr);
        outputs[i] = thread_data[i].result;
    }

    cout << "[HIDDEN LAYER " << layer_num << "] Neuron outputs: ";
    for (double val : outputs) cout << fixed << setprecision(4) << val << " ";
    cout << "\n" << endl;

    int count = outputs.size();
    write(pipe_out, &count, sizeof(int));
    write(pipe_out, outputs.data(), count * sizeof(double));

    pthread_mutex_destroy(&result_mutex);
    close(pipe_out);
}

// Output Layer Process
void output_layer_process(int pipe_in, int pipe_out, int neurons_per_layer,
    vector<vector<double>>& layer_weights) {
    cout << "[OUTPUT LAYER PROCESS] PID: " << getpid() << endl;

    int input_count;
    read(pipe_in, &input_count, sizeof(int));
    vector<double> inputs(input_count);
    read(pipe_in, inputs.data(), input_count * sizeof(double));
    close(pipe_in);

    cout << "Received " << input_count << " inputs: ";
    for (double val : inputs) cout << fixed << setprecision(4) << val << " ";
    cout << endl;

    pthread_mutex_init(&result_mutex, nullptr);

    vector<pthread_t> threads(neurons_per_layer);
    vector<ThreadData> thread_data(neurons_per_layer);
    vector<double> outputs(neurons_per_layer);

    for (int i = 0; i < neurons_per_layer; i++) {
        thread_data[i].neuron_id = i;
        thread_data[i].inputs = inputs;
        thread_data[i].weights = layer_weights[i];

        pthread_create(&threads[i], nullptr, neuron_compute, &thread_data[i]);
    }

    for (int i = 0; i < neurons_per_layer; i++) {
        pthread_join(threads[i], nullptr);
        outputs[i] = thread_data[i].result;
    }

    cout << "[OUTPUT LAYER] Neuron outputs: ";
    for (double val : outputs) cout << fixed << setprecision(4) << val << " ";
    cout << endl;

    double total_output = 0.0;
    for (double val : outputs) total_output += val;

    double fx1 = (total_output * total_output + total_output + 1) / 2.0;
    double fx2 = (total_output * total_output - total_output) / 2.0;

    cout << "Total output: " << fixed << setprecision(4) << total_output << endl;
    cout << "f(x1) = " << fixed << setprecision(4) << fx1 << endl;
    cout << "f(x2) = " << fixed << setprecision(4) << fx2 << endl;
    cout << "\n" << endl;

    // Write backward values to dedicated pipe
    vector<double> backward_values = { fx1, fx2 };
    int count = 2;
    write(pipe_out, &count, sizeof(int));
    write(pipe_out, backward_values.data(), count * sizeof(double));

    pthread_mutex_destroy(&result_mutex);
    close(pipe_out);
}

int main() {
    cout << "\n=== Multi-Core Neural Network Simulation ===\n" << endl;

    int num_hidden_layers, neurons_per_layer;
    cout << "Enter number of hidden layers: ";
    cin >> num_hidden_layers;
    cout << "Enter number of neurons per hidden/output layer: ";
    cin >> neurons_per_layer;
    cout << endl;

    ifstream input_file("input.txt");
    if (!input_file.is_open()) {
        cerr << "Error: Cannot open input.txt" << endl;
        return 1;
    }

    vector<vector<double>> all_weights;
    vector<double> initial_inputs;
    string line;
    int line_num = 0;

    while (getline(input_file, line)) {
        vector<double> values = parse_line(line);
        if (line_num == 0) initial_inputs = values;
        else all_weights.push_back(values);
        line_num++;
    }
    input_file.close();

    int total_layers = 1 + num_hidden_layers + 1; // input + hidden + output

    int pipes[total_layers + 1][2];
    for (int i = 0; i < total_layers + 1; i++) pipe(pipes[i]);

    int backward_pipe[2];
    pipe(backward_pipe); // For backward values

    // Prepare weights per layer
    vector<vector<vector<double>>> layer_weights;
    int weight_idx = 0;

    vector<vector<double>> input_weights;
    for (int i = 0; i < 2; i++) input_weights.push_back(all_weights[weight_idx++]);
    layer_weights.push_back(input_weights);

    for (int layer = 0; layer < num_hidden_layers; layer++) {
        vector<vector<double>> hidden_weights;
        for (int i = 0; i < neurons_per_layer; i++) hidden_weights.push_back(all_weights[weight_idx++]);
        layer_weights.push_back(hidden_weights);
    }

    vector<vector<double>> output_weights;
    for (int i = 0; i < neurons_per_layer; i++) output_weights.push_back(all_weights[weight_idx++]);
    layer_weights.push_back(output_weights);

    vector<pid_t> child_pids;

    // --- FORWARD PASS 1 ---
    pid_t pid = fork();
    if (pid == 0) {
        for (int i = 0; i < total_layers + 1; i++) {
            if (i != 0) close(pipes[i][1]);
            close(pipes[i][0]);
        }
        close(pipes[0][0]);
        input_layer_process(pipes[0][1], initial_inputs, layer_weights[0], neurons_per_layer);
        exit(0);
    }
    child_pids.push_back(pid);

    for (int layer = 0; layer < num_hidden_layers; layer++) {
        pid = fork();
        if (pid == 0) {
            for (int i = 0; i < total_layers + 1; i++) {
                if (i != layer && i != layer + 1) {
                    close(pipes[i][0]);
                    close(pipes[i][1]);
                }
            }
            close(pipes[layer][1]);
            close(pipes[layer + 1][0]);
            hidden_layer_process(pipes[layer][0], pipes[layer + 1][1], layer + 1, neurons_per_layer, layer_weights[layer + 1]);
            exit(0);
        }
        child_pids.push_back(pid);
    }

    pid = fork();
    if (pid == 0) {
        int layer = num_hidden_layers;
        for (int i = 0; i < total_layers + 1; i++) {
            if (i != layer && i != layer + 1) {
                close(pipes[i][0]);
                close(pipes[i][1]);
            }
        }
        close(pipes[layer][1]);
        close(backward_pipe[0]); // output layer writes backward values
        output_layer_process(pipes[layer][0], backward_pipe[1], neurons_per_layer, layer_weights[layer + 1]);
        exit(0);
    }
    child_pids.push_back(pid);

    for (int i = 0; i < total_layers + 1; i++) {
        close(pipes[i][0]);
        close(pipes[i][1]);
    }

    for (pid_t child_pid : child_pids) waitpid(child_pid, nullptr, 0);

    // Read backward values
    close(backward_pipe[1]); // parent closes write
    int back_count;
    read(backward_pipe[0], &back_count, sizeof(int));
    double back_values[2];
    read(backward_pipe[0], back_values, back_count * sizeof(double));
    close(backward_pipe[0]);

    cout << "\nBackward values for Forward Pass 2:\n";
    cout << "f(x1) = " << back_values[0] << ", f(x2) = " << back_values[1] << "\n" << endl;

    // --- FORWARD PASS 2 ---
    vector<double> new_inputs = { back_values[0], back_values[1] };

    child_pids.clear();

    int pipes2[total_layers + 1][2];
    for (int i = 0; i < total_layers + 1; i++) pipe(pipes2[i]);

    pid = fork();
    if (pid == 0) {
        for (int i = 0; i < total_layers + 1; i++) {
            if (i != 0) close(pipes2[i][1]);
            close(pipes2[i][0]);
        }
        close(pipes2[0][0]);
        input_layer_process(pipes2[0][1], new_inputs, layer_weights[0], neurons_per_layer);
        exit(0);
    }
    child_pids.push_back(pid);

    for (int layer = 0; layer < num_hidden_layers; layer++) {
        pid = fork();
        if (pid == 0) {
            for (int i = 0; i < total_layers + 1; i++) {
                if (i != layer && i != layer + 1) {
                    close(pipes2[i][0]);
                    close(pipes2[i][1]);
                }
            }
            close(pipes2[layer][1]);
            close(pipes2[layer + 1][0]);
            hidden_layer_process(pipes2[layer][0], pipes2[layer + 1][1], layer + 1, neurons_per_layer, layer_weights[layer + 1]);
            exit(0);
        }
        child_pids.push_back(pid);
    }

    pid = fork();
    if (pid == 0) {
        int layer = num_hidden_layers;
        for (int i = 0; i < total_layers + 1; i++) {
            if (i != layer && i != layer + 1) {
                close(pipes2[i][0]);
                close(pipes2[i][1]);
            }
        }
        close(pipes2[layer][1]);
        close(pipes2[layer + 1][0]);
        output_layer_process(pipes2[layer][0], pipes2[layer + 1][1], neurons_per_layer, layer_weights[layer + 1]);
        exit(0);
    }
    child_pids.push_back(pid);

    for (int i = 0; i < total_layers + 1; i++) {
        close(pipes2[i][0]);
        close(pipes2[i][1]);
    }

    for (pid_t child_pid : child_pids) waitpid(child_pid, nullptr, 0);

    cout << "Forward Pass 2 completed.\n" << endl;
    cout << "=== Simulation Complete ===" << endl;

    return 0;
}
