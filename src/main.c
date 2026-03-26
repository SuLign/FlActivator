//
//  main.c
//  Activator
//
//  Created by SuJingling on 2026/3/17.
//

#include "Definitions/neural.h"
#include <time.h>

int main(int argc, const char *argv[])
{
    neural_network network;
    int time_val = (int)time(0);
    srand(time_val);
    int is_train_mode = !(argv != 0 && argv[1] != 0 && argv[1][1] == 't');

    if (is_train_mode)
    {
        int sample_count = 1000;
        int input_level = 2;
        int output_level = 1;
        int hidden_levels[] = {20, 20, 20, 20, 20};
        create_net(input_level, output_level, sizeof(hidden_levels) / sizeof(int),
                   hidden_levels, &network);
        double **input_datas = (double **)malloc(sizeof(double *) * sample_count);
        double **output_datas = (double **)malloc(sizeof(double *) * sample_count);

        for (int i = 0; i < sample_count; i++)
        {
            input_datas[i] = (double *)malloc(sizeof(double) * input_level);
            output_datas[i] = (double *)malloc(sizeof(double) * output_level);
            input_datas[i][0] = (double)(rand() % 100) / 100.0;
            input_datas[i][1] = (double)(rand() % 100) / 100.0;
            output_datas[i][0] = input_datas[i][0] * 0.5 + input_datas[i][1] * input_datas[i][1];
            // output_datas[i][0] = sin(input_datas[i][0] * 0.2) + input_datas[i][1];
        }
        train(1000, sample_count, 0.1, input_datas, output_datas, &network);
        for (int i = 0; i < 10; i++)
        {
            input_datas[i][0] = (double)(rand() % 100) / 100.0;
            input_datas[i][1] = (double)(rand() % 100) / 100.0;
            predict(input_datas[i], &network, output_datas[i]);
            printf("%f + %f :  %f --- %f\n", input_datas[i][0], input_datas[i][1],
                   output_datas[i][0], input_datas[i][0] * 0.5 + input_datas[i][1] * input_datas[i][1]);
            // printf("%f + %f :  %f --- %f\n", input_datas[i][0], input_datas[i][1],
            //        output_datas[i][0], sin(input_datas[i][0] * 0.2) + input_datas[i][1]);
        }
        save_network("./.weights", &network);
        save_network_txt("./weights.txt", &network);
    }
    else
    {
        int sample_count = 10;
        load_network("./.weights", &network);
        double **input_datas = (double **)malloc(sizeof(double *) * sample_count);
        double **output_datas = (double **)malloc(sizeof(double *) * sample_count);
        for (int i = 0; i < sample_count; i++)
        {
            input_datas[i] = (double *)malloc(sizeof(double) * network.input_level);
            output_datas[i] = (double *)malloc(sizeof(double) * network.output_level);
            input_datas[i][0] = (double)rand() / RAND_MAX / 2;
            input_datas[i][1] = (double)rand() / RAND_MAX / 2;
            predict(input_datas[i], &network, output_datas[i]);
            printf("%f + %f :  %f (%f)\n", input_datas[i][0], input_datas[i][1],
                   output_datas[i][0],sin(input_datas[i][0] * 0.2) + input_datas[i][1]);
        }
    }
    return EXIT_SUCCESS;
}
