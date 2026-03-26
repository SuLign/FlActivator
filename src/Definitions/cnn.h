//
//  neural.h
//  Activator
//
//  Created by SuJingling on 2026/3/17.
//

#ifndef __H_CNN_NEURAL_HEADER_
#define __H_CNN_NEURAL_HEADER_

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
} cnn_neural_unit, *cnn_neural_layer;

typedef struct{
    int stride;
    
    double** weights;
} cnn_kernel;

typedef struct
{
    int input_level;
    int output_level;
    int hidden_layer_count;
    int *hidden_layer_levels;
    cnn_neural_layer input_layer;
    cnn_neural_layer *hidden_layers;
    cnn_neural_layer output_layer;
} cnn_neural_network;
#pragma pack(pop)

#endif // !__H_NEURAL_HEADER_
