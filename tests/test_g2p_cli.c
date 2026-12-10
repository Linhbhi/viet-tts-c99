#include "../csrc/g2p_vi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int ver = 5;
    if (argc > 1 && strcmp(argv[1], "--v6") == 0) ver = 6;
    else if (argc > 1 && strcmp(argv[1], "--v7") == 0) ver = 7;
    char line[4096];
    int32_t ids[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        int n = (ver == 7) ? vtts_text_to_ids_v7(line, ids, 4096, 1)
              : (ver == 6) ? vtts_text_to_ids_v6(line, ids, 4096, 1)
                           : vtts_text_to_ids_v5(line, ids, 4096, 1);
        if (n < 0) {
            printf("ERR\n");
            continue;
        }
        for (int i = 0; i < n; i++) {
            if (i > 0) putchar(' ');
            printf("%d", ids[i]);
        }
        putchar('\n');
    }
    return 0;
}
