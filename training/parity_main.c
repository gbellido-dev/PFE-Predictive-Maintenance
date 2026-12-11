/* parity_main.c -- runs the REAL firmware code (vibe_ai.h) on the PC.
 * stdin: binary records [float rpm][float x[1024]][float y[1024]][float z[1024]]
 * stdout: one line per record: pred feat0 .. feat20                    */
#include <stdio.h>
#include "vibe_ai.h"
int main(void) {
  static float x[AI_WIN], y[AI_WIN], z[AI_WIN];
  float rpm, feats[N_FEATURES], probs[N_CLASSES];
  while (fread(&rpm, 4, 1, stdin) == 1 && fread(x, 4, AI_WIN, stdin) == AI_WIN &&
         fread(y, 4, AI_WIN, stdin) == AI_WIN && fread(z, 4, AI_WIN, stdin) == AI_WIN) {
    ai_extract_features(x, y, z, rpm, feats);
    printf("%d", ai_predict(feats, probs));
    for (int i = 0; i < N_FEATURES; i++) printf(" %.9g", feats[i]);
    printf("\n");
  }
  return 0;
}
