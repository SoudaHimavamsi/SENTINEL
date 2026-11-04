# SENTINEL Architecture

```text
SKAB SensorStream -> Preprocessor -> Temporal CNN
                                  -> Isolation Forest
                                  -> Agreement Engine
                                       AGREE -> detector result
                                       DISAGREE -> Fault Memory
                                                 -> Tiebreaker
                                                 -> HITL
                                                 -> resolved memory case

C-MAPSS observations -> SensorEnvelope -> RULAdapter -> existing RULService
                                                  -> forecast/history

Both paths -> existing FastAPI adapter -> React dashboard
```

The envelope is for correlation only. SKAB's eight sensors never become
C-MAPSS features, and missing C-MAPSS channels are never fabricated.
