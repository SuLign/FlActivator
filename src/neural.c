//
//  neural.c
//  Activator
//
//  Created by SuJingling on 2026/3/17.
//

#define USE_SIGMOID 0

#include "Definitions/neural.h"

double sigmoid(double x) { return 1 / (1 + exp(-x)); }

double relu(double x) { return x > 0 ? x : 0; }

double leaky_relu(double x) { return x > 0 ? x : x * 0.01; }

int create_net(int input_level, int output_level, int hidden_layer_count,
               int *hidden_layer_levels, neural_network *network)
{
    network->input_level = input_level;
    network->output_level = output_level;
    network->hidden_layer_count = hidden_layer_count;
    network->hidden_layer_levels = hidden_layer_levels;
    network->input_layer = (neural_layer)malloc(sizeof(neural_unit) * input_level);
    init_layer(network->input_level, network->hidden_layer_levels[0], network->input_layer);
    network->output_layer = (neural_layer)malloc(sizeof(neural_unit) * output_level);
    init_layer(network->output_level, 0, network->output_layer);
    network->hidden_layers = (neural_layer *)malloc(sizeof(neural_layer) * hidden_layer_count);
    for (int i = 0; i < hidden_layer_count; i++)
    {
        network->hidden_layers[i] = (neural_layer)malloc(sizeof(neural_unit) * hidden_layer_levels[i]);
        int next_level = 0;
        if (i == hidden_layer_count - 1)
        {
            next_level = output_level;
        }
        else
        {
            next_level = hidden_layer_levels[i + 1];
        }
        init_layer(network->hidden_layer_levels[i], next_level, network->hidden_layers[i]);
    }
    return 1;
}

int init_layer(int level, int next_layer_level, neural_layer layer)
{
    for (int i = 0; i < level; i++)
    {
        layer[i].val = 0;
        double stddev = sqrt(2.0 / level);
        layer[i].bias = ((double)rand() / RAND_MAX * 2 - 1) * 0.001f;
        layer[i].next_layer_level = next_layer_level;
        layer[i].next_layer_unit_weights = (double *)malloc(sizeof(double) * next_layer_level);
        for (int wi = 0; wi < next_layer_level; wi++)
        {
            layer[i].next_layer_unit_weights[wi] = stddev * ((double)rand() / RAND_MAX * 2.0 - 1.0);
        }
    }
    return 1;
}

void predict(double *input_data, neural_network *network, double *output_datas)
{
    for (int i = 0; i < network->input_level; i++)
    {
        network->input_layer[i].val = input_data[i];
    }
    neural_layer curr_layer = network->input_layer;
    neural_layer next_layer = network->hidden_layers[0];

    int curr_level = network->input_level;
    int next_level = network->hidden_layer_levels[0];

    forward_layer(curr_layer, next_layer, curr_level, next_level, USE_SIGMOID);
    for (int i = 1; i < network->hidden_layer_count; i++)
    {
        curr_layer = next_layer;
        next_layer = network->hidden_layers[i];
        curr_level = next_level;
        next_level = network->hidden_layer_levels[i];
        forward_layer(curr_layer, next_layer, curr_level, next_level, USE_SIGMOID);
    }
    forward_layer(network->hidden_layers[network->hidden_layer_count - 1],
                  network->output_layer,
                  network->hidden_layer_levels[network->hidden_layer_count - 1],
                  network->output_level, 2);
    for (int i = 0; i < network->output_level; i++)
    {
        output_datas[i] = network->output_layer[i].val;
    }
}

void forward_layer(neural_layer curr_layer, neural_layer next_layer,
                   int curr_level, int next_level, int use_sigmoid)
{
    for (int j = 0; j < next_level; j++)
    {
        double sum = next_layer[j].bias;
        for (int i = 0; i < curr_level; i++)
        {
            sum += curr_layer[i].next_layer_unit_weights[j] * curr_layer[i].val;
        }
        next_layer[j].sum_val = sum;
        if (use_sigmoid == 1)
            next_layer[j].val = sigmoid(sum);
        else if (use_sigmoid == 2)
            next_layer[j].val = sum;
        else
            next_layer[j].val = leaky_relu(sum);
    }
}

void backward_propagation(double learn_rate, double *target_data,
                          neural_network *network)
{
    double **deltas =
        (double **)malloc(sizeof(double *) * (network->hidden_layer_count + 1));
    deltas[network->hidden_layer_count] =
        (double *)malloc(sizeof(double) * network->output_level);
    for (int j = 0; j < network->output_level; j++)
    {
        deltas[network->hidden_layer_count][j] =
            (network->output_layer[j].val - target_data[j]);
    }

    for (int i = network->hidden_layer_count - 1; i >= 0; i--)
    {
        int curr_level = i == network->hidden_layer_count - 1
                             ? network->output_level
                             : network->hidden_layer_levels[i + 1];
        int prev_level = network->hidden_layer_levels[i];
        neural_layer curr_layer = i == network->hidden_layer_count - 1
                                      ? network->output_layer
                                      : network->hidden_layers[i + 1];
        neural_layer prev_layer = network->hidden_layers[i];
        deltas[i] = (double *)malloc(sizeof(double) * prev_level);
        backward_layer(curr_layer, prev_layer, curr_level, prev_level,
                       deltas[i + 1], deltas[i], USE_SIGMOID);
    }
    for (int i = 0; i <= network->hidden_layer_count; i++)
    {
        int curr_level =
            i == 0 ? network->input_level : network->hidden_layer_levels[i - 1];
        int next_level = i == network->hidden_layer_count
                             ? network->output_level
                             : network->hidden_layer_levels[i];
        neural_layer curr_layer =
            i == 0 ? network->input_layer : network->hidden_layers[i - 1];
        for (int j = 0; j < curr_level; j++)
        {
            for (int k = 0; k < next_level; k++)
            {
                curr_layer[j].next_layer_unit_weights[k] -=
                    learn_rate * deltas[i][k] * curr_layer[j].val;
            }
        }
        
        neural_layer to_layer;
        if (i < network->hidden_layer_count)
        {
            to_layer = network->hidden_layers[i];        // 对应 hidden_layers[0..H-1]
        }
        else
        {
            to_layer = network->output_layer;            // 对应输出层
        }

        for (int j = 0; j < next_level; j++)
        {
            to_layer[j].bias -= learn_rate * deltas[i][j];
        }
    }
    for (int i = 0; i <= network->hidden_layer_count; i++)
    {
        free(deltas[i]);
    }
    free(deltas);
}

void backward_layer(neural_layer curr_layer, neural_layer prev_layer,
                    int curr_level, int prev_level, double *curr_deltas,
                    double *prev_deltas, int use_sigmoid)
{
    for (int i = 0; i < prev_level; i++)
    {
        double sum = 0.0;
        for (int j = 0; j < curr_level; j++)
        {
            sum += curr_deltas[j] * prev_layer[i].next_layer_unit_weights[j];
        }
        if (use_sigmoid)
            prev_deltas[i] =
                sum * prev_layer[i].val * (1 - prev_layer[i].val);
        else
            prev_deltas[i] = sum * (prev_layer[i].val > 0 ? 1 : 0.01);
    }
}

void train(int train_epoches, int samples_count, double learn_rate,
           double **input_datas, double **output_datas, neural_network *network)
{
    for (int epoch = 0; epoch < train_epoches; epoch++)
    {
        double *output_data =
            (double *)malloc(sizeof(double) * network->output_level);
        for (int sample_ind = 0; sample_ind < samples_count; sample_ind++)
        {
            predict(input_datas[sample_ind], network, output_data);
            backward_propagation(learn_rate, output_datas[sample_ind], network);
        }
        free(output_data);
    }
}

void save_network(const char *filename, neural_network *network)
{
    FILE *file = fopen(filename, "wb+");
    if (file == 0)
        return;
    fwrite(network, sizeof(int), 3, file);
    fwrite(network->hidden_layer_levels, sizeof(int),
           network->hidden_layer_count, file);
    save_layer(file, network->input_layer, network->input_level);
    for (int i = 0; i < network->hidden_layer_count; i++)
    {
        save_layer(file, network->hidden_layers[i],
                   network->hidden_layer_levels[i]);
    }
    save_layer(file, network->output_layer, network->output_level);
    fclose(file);
}

void save_layer(FILE *file, neural_layer layer, int layer_level)
{
    for (int i = 0; i < layer_level; i++)
    {
        fwrite(&(layer[i]), sizeof(int), 1, file);
        fwrite(&(layer[i].val), sizeof(double), 3, file);
        fwrite(layer[i].next_layer_unit_weights, sizeof(double),
               layer[i].next_layer_level, file);
    }
}

void save_network_txt(const char *filename, neural_network *network)
{
    FILE *file = fopen(filename, "w+");
    if (file == 0)
        return;
    fprintf(file,
            "Summery\n====================\nInput Level\t\t%d\nOutput "
            "Level\t\t%d\nHidden Layer Count\t\t%d\n",
            network->input_level, network->output_level,
            network->hidden_layer_count);
    save_layer_txt(file, network->input_layer, "Input Layer",
                   network->input_level);
    for (int i = 0; i < network->hidden_layer_count; i++)
    {
        save_layer_txt(file, network->hidden_layers[i], "Hidden Layer",
                       network->hidden_layer_levels[i]);
    }
    save_layer_txt(file, network->output_layer, "Output Layer",
                   network->output_level);
    fclose(file);
}

void save_layer_txt(FILE *file, neural_layer layer, const char *layer_name,
                    int layer_level)
{
    fprintf(file, "Layer: [%s]\n--------------------\n", layer_name);
    for (int i = 0; i < layer_level; i++)
    {
        fprintf(file,
                "\tUnit[%03d]\n"
                "\tBias\t\t%.5f\n"
                "\tValue\t\t%.5f\n"
                "\tWeights:\n",
                i, layer[i].bias, layer[i].val);
        for (int j = 0; j < layer[i].next_layer_level; j++)
        {
            fprintf(file, "\t\tW[%d] : %.5f\n", j,
                    layer[i].next_layer_unit_weights[j]);
        }
    }
}

void load_network(const char *filename, neural_network *network)
{
    FILE *file = fopen(filename, "rb+");
    if (file == 0)
        return;
    fread(network, sizeof(int), 3, file);
    printf("load network : %s\n", filename);
    printf("Input Level : %d\n", network->input_level);
    printf("Output Level : %d\n", network->output_level);
    printf("Hidden Layer Count : %d\n", network->hidden_layer_count);
    network->hidden_layer_levels =
        (int *)malloc(sizeof(int) * network->hidden_layer_count);
    fread(network->hidden_layer_levels, sizeof(int),
          network->hidden_layer_count, file);
    for (int i = 0; i < network->hidden_layer_count; i++)
    {
        printf("\tHidden Layer[%d] Level: %d\n", i,
               network->hidden_layer_levels[i]);
    }
    network->input_layer =
        (neural_layer)malloc(sizeof(neural_unit) * network->input_level);
    network->output_layer =
        (neural_layer)malloc(sizeof(neural_unit) * network->output_level);
    network->hidden_layers = (neural_layer *)malloc(
        sizeof(neural_layer) * network->hidden_layer_count);
    load_layer(file, network->input_layer, network->input_level);
    for (int i = 0; i < network->hidden_layer_count; i++)
    {
        network->hidden_layers[i] = (neural_layer)malloc(
            sizeof(neural_unit) * network->hidden_layer_levels[i]);
        load_layer(file, network->hidden_layers[i],
                   network->hidden_layer_levels[i]);
    }
    load_layer(file, network->output_layer, network->output_level);
    fclose(file);
}

void load_layer(FILE *file, neural_layer layer, int layer_level)
{
    printf("Layer Level: %d\n", layer_level);
    for (int i = 0; i < layer_level; i++)
    {
        printf("\tUnit[%d]\n", i);
        fread(&layer[i], sizeof(int), 1, file);
        layer[i].next_layer_unit_weights =
            (double *)malloc(sizeof(double) * layer[i].next_layer_level);
        fread(&(layer[i].val), sizeof(double), 3, file);
        fread(layer[i].next_layer_unit_weights, sizeof(double),
              layer[i].next_layer_level, file);
        for (int j = 0; j < layer[i].next_layer_level; j++)
        {
            printf("\t\tWeights[%d] : %f\n", i,
                   layer[i].next_layer_unit_weights[j]);
        }
    }
}
