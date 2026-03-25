//
//  neural.h
//  Activator
//
//  Created by SuJingling on 2026/3/17.
//

#ifndef __H_NEURAL_HEADER_
#define __H_NEURAL_HEADER_

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#pragma pack(push, 1)
typedef struct
{
    int next_layer_level;
    double val;
    double sum_val;
    double bias;
    double *next_layer_unit_weights;
} neural_unit, *neural_layer;

typedef struct
{
    int input_level;
    int output_level;
    int hidden_layer_count;
    int *hidden_layer_levels;
    neural_layer input_layer;
    neural_layer *hidden_layers;
    neural_layer output_layer;
} neural_network;
#pragma pack(pop)

double sigmoid(double x);

double relu(double x);

double leaky_relu(double x);

inline double sigmoid_derivator(double x)
{
    double v = sigmoid(x);
    return v * (1 - v);
}

int create_net(int input_level, int output_level, int hidden_layer_count,
               int *hidden_layer_levels, neural_network *network);

int init_layer(int level, int next_layer_level, neural_layer layer);

void save_network(const char *filename, neural_network *network);

void save_layer(FILE *file, neural_layer layer, int layer_level);

void save_network_txt(const char *filename, neural_network *network);

void save_layer_txt(FILE *file, neural_layer layer, const char *layer_name,
                    int layer_level);

void load_network(const char *filename, neural_network *network);

void load_layer(FILE *file, neural_layer layer, int layer_level);

void predict(double *input_data, neural_network *network, double *output_datas);

void forward_layer(neural_layer curr_layer, neural_layer next_layer,
                   int curr_level, int next_level, int use_sigmoid);

void backward_layer(neural_layer curr_layer, neural_layer prev_layer,
                    int curr_level, int prev_level, double *curr_deltas,
                    double *prev_deltas, int use_sigmoid);

void backward_propagation(double learn_rate, double *target_data, neural_network *network);

void train(int train_epoches, int samples_count, double learn_rate,
           double **input_datas, double **output_datas, neural_network *network);
#endif // !__H_NEURAL_HEADER_
