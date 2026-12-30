
import React, { useState, useEffect, useRef } from 'react';
import { Timer, Zap, Loader2, AlertTriangle, CheckCircle2, Activity, Radio, Volume2 } from 'lucide-react';
import { GameState, PitStopPrediction, SportType } from '../types';
import { hasGeminiKey, predictBestTime } from '../services/geminiService';

// Set GAME_STATE_URL to connect the backend /game-state feed
const GAME_STATE_URL = process.env.GAME_STATE_URL;

interface PitStopPredictorProps {
  currentSport: SportType;
}

const makeInitialSimulatedState = (sport: SportType): GameState => ({
  sport,
  currentPeriod: sport === SportType.BASEBALL ? 'Top 1st' : sport === SportType.SOCCER ? '1st Half' : '1st Quarter',
  timeRemaining: '12:45',
  recentEvent: 'Game started',
  isCommercialBreak: false,
  score: { home: 0, away: 0 },
  gamePhase: 'LIVE'
});

const scoreDeltaForEvent = (sport: SportType, event: string): number => {
  if (sport === SportType.SOCCER) return event === 'Goal!' ? 1 : 0;
  if (sport === SportType.FOOTBALL) return event === 'Touchdown!' ? 6 : 0;
  if (sport === SportType.BASEBALL) return event === 'Home Run!' ? 1 : 0;
  if (sport === SportType.BASKETBALL) return event === '3-Pointer!' ? 3 : 0;
  return 0;
};

const POLL_INTERVAL_MS = 8000;
const POLL_TIMEOUT_MS = 6000;

const PitStopPredictor: React.FC<PitStopPredictorProps> = ({ currentSport }) => {
  // The backend feed only covers soccer
  const feedUrl = currentSport === SportType.SOCCER ? GAME_STATE_URL : '';
  const isSimulated = !feedUrl;
  const [gameState, setGameState] = useState<GameState | null>(
    isSimulated ? makeInitialSimulatedState(currentSport) : null
  );
  const [prediction, setPrediction] = useState<PitStopPrediction | null>(null);
  const [predictionUnavailable, setPredictionUnavailable] = useState(!hasGeminiKey);
  const [loading, setLoading] = useState(false);
  const [isAutoSyncing, setIsAutoSyncing] = useState(true);
  const [pollFailed, setPollFailed] = useState(false);

  const lastAnalyzedState = useRef<string>('');
  const pollSeqRef = useRef(0);
  const predictSeqRef = useRef(0);

  const invalidatePrediction = (unavailable: boolean) => {
    predictSeqRef.current += 1;
    setPrediction(null);
    setLoading(false);
    setPredictionUnavailable(unavailable);
    lastAnalyzedState.current = '';
  };

  useEffect(() => {
    if (!isAutoSyncing) return;

    if (feedUrl) {
      let active = true;
      let timerId: ReturnType<typeof setTimeout> | null = null;
      let controller: AbortController | null = null;

      const poll = async () => {
        if (!active) return;
        const seq = ++pollSeqRef.current;
        const reqController = new AbortController();
        controller = reqController;
        const timeoutId = setTimeout(() => reqController.abort(), POLL_TIMEOUT_MS);

        try {
          const res = await fetch(feedUrl, { signal: reqController.signal });
          if (!active || seq !== pollSeqRef.current) return;
          if (!res.ok) {
            setPollFailed(true);
            invalidatePrediction(true);
            return;
          }
          const data = (await res.json()) as GameState;
          if (!active || seq !== pollSeqRef.current) return;
          setGameState(data);
          setPollFailed(false);
        } catch (e) {
          if (!active || seq !== pollSeqRef.current) return;
          console.error('Game state fetch failed:', e);
          setPollFailed(true);
          invalidatePrediction(true);
        } finally {
          clearTimeout(timeoutId);
          if (controller === reqController) {
            controller = null;
          }
          if (active && seq === pollSeqRef.current) {
            timerId = setTimeout(poll, POLL_INTERVAL_MS);
          }
        }
      };

      poll();
      return () => {
        active = false;
        pollSeqRef.current += 1;
        if (timerId !== null) clearTimeout(timerId);
        if (controller !== null) controller.abort();
      };
    }

    const interval = setInterval(() => {
      setGameState(prev => {
        const base = prev ?? makeInitialSimulatedState(currentSport);
        const events = {
          [SportType.FOOTBALL]: ['Touchdown!', 'Incomplete Pass', 'TV Timeout', 'First Down', 'Official Review', 'Punt coming up'],
          [SportType.BASEBALL]: ['Strikeout', 'Home Run!', 'Pitching Change', 'Between Innings', 'Full Count', 'Foul Ball'],
          [SportType.BASKETBALL]: ['3-Pointer!', 'Foul called', 'Full Timeout', 'Free Throws', 'Substitution', 'Fast Break'],
          [SportType.SOCCER]: ['Goal!', 'Yellow Card', 'Corner Kick', 'Injury Delay', 'Offside', 'Goal Kick']
        };

        const sportEvents = events[base.sport] || events[SportType.FOOTBALL];
        const newEvent = sportEvents[Math.floor(Math.random() * sportEvents.length)];
        const isComm = newEvent.toLowerCase().includes('timeout') || newEvent.toLowerCase().includes('between') || Math.random() > 0.85;
        const delta = scoreDeltaForEvent(base.sport, newEvent);

        return {
          ...base,
          recentEvent: newEvent,
          isCommercialBreak: isComm,
          gamePhase: isComm ? 'BREAK' : 'LIVE',
          score: delta > 0 ? { ...base.score, home: base.score.home + delta } : base.score,
          timeRemaining: `${Math.floor(Math.random() * 15)}:${Math.floor(Math.random() * 60).toString().padStart(2, '0')}`
        };
      });
    }, POLL_INTERVAL_MS);

    return () => clearInterval(interval);
  }, [isAutoSyncing, currentSport]);

  useEffect(() => {
    setPollFailed(false);
    invalidatePrediction(!hasGeminiKey);
    if (isSimulated) {
      setGameState(makeInitialSimulatedState(currentSport));
    } else {
      setGameState(null);
    }
  }, [currentSport, isSimulated]);

  useEffect(() => {
    if (!gameState) {
      invalidatePrediction(!hasGeminiKey);
      return;
    }
    if (!hasGeminiKey) {
      invalidatePrediction(true);
      return;
    }
    if (pollFailed) {
      invalidatePrediction(true);
      return;
    }
    if (gameState.gamePhase === 'FINAL') {
      invalidatePrediction(false);
      return;
    }
    const { gamePhase, isCommercialBreak, score, recentEvent } = gameState;
    const stateKey = [gamePhase, isCommercialBreak, score.home, score.away, recentEvent].join('|');
    if (stateKey === lastAnalyzedState.current) return;

    // Invalidate any pending prediction for the previous state before starting a new one
    invalidatePrediction(false);

    // Sample some non-break events instead of analyzing every update
    if (gameState.isCommercialBreak || Math.random() > 0.6) {
      const seq = ++predictSeqRef.current;
      setLoading(true);
      predictBestTime(gameState).then(result => {
        if (seq !== predictSeqRef.current) return;
        if (result === null) {
          invalidatePrediction(true);
          return;
        }
        setPrediction(result);
        setPredictionUnavailable(false);
        setLoading(false);
        lastAnalyzedState.current = stateKey;
      });
    }
  }, [gameState, pollFailed]);

  const getStatusStyles = (rec: string) => {
    switch (rec) {
      case 'GO_NOW': return 'border-emerald-500/30 bg-emerald-500/5 text-emerald-400';
      case 'URGENT': return 'border-amber-500/30 bg-amber-500/5 text-amber-400';
      case 'WAIT': return 'border-rose-500/30 bg-rose-500/5 text-rose-400';
      default: return 'border-slate-700 bg-slate-800/50 text-slate-400';
    }
  };

  return (
    <div className="flex flex-col gap-4">
      <div className="bg-slate-900 border border-slate-800 rounded-3xl overflow-hidden shadow-2xl">
        <div className="bg-slate-800/50 px-5 py-3 flex justify-between items-center border-b border-slate-800">
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full ${pollFailed ? 'bg-rose-500' : isSimulated ? 'bg-amber-400' : gameState ? 'bg-red-500 animate-ping' : 'bg-slate-500'}`} />
            <span className="text-[10px] font-black uppercase tracking-[0.2em] text-slate-400">
              {isSimulated ? 'Game Feed (Simulated)' : 'Game Feed'}
            </span>
          </div>
          <div className={`flex items-center gap-1.5 px-2 py-0.5 bg-slate-950 rounded-full border ${pollFailed ? 'border-rose-500/40' : isSimulated ? 'border-amber-500/40' : 'border-slate-700/50'}`}>
            <Radio className={`w-3 h-3 ${pollFailed ? 'text-rose-400' : isSimulated ? 'text-amber-400' : 'text-blue-400'}`} />
            <span className={`text-[9px] font-bold uppercase ${pollFailed ? 'text-rose-400' : isSimulated ? 'text-amber-400' : 'text-blue-400'}`}>
              {pollFailed ? 'Feed error' : isSimulated ? 'Simulated' : gameState ? 'Automated' : 'Connecting'}
            </span>
          </div>
        </div>

        <div className="p-6">
          {!gameState ? (
            <div className="py-8 text-center text-slate-400 text-sm font-medium">
              {pollFailed ? 'Game state unavailable (feed request failed).' : 'Waiting for game state feed...'}
            </div>
          ) : (
            <>
              <div className="flex justify-between items-center mb-6">
                <div className="text-center">
                  <div className="text-3xl font-black text-white">{gameState.score.home}</div>
                  <div className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mt-1">HOME</div>
                </div>
                <div className="flex flex-col items-center">
                  <div className="px-3 py-1 bg-slate-950 border border-slate-800 rounded-lg text-blue-400 font-mono text-sm font-bold shadow-inner">
                    {gameState.timeRemaining}
                  </div>
                  <div className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mt-1">
                    {gameState.currentPeriod}
                  </div>
                </div>
                <div className="text-center">
                  <div className="text-3xl font-black text-white">{gameState.score.away}</div>
                  <div className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mt-1">AWAY</div>
                </div>
              </div>

              <div className="flex items-center gap-4 p-3 bg-slate-950/50 rounded-2xl border border-slate-800/50">
                <div className="flex-shrink-0 w-10 h-10 bg-blue-600/10 rounded-xl flex items-center justify-center">
                  <Activity className="w-5 h-5 text-blue-500" />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="text-[10px] font-black text-slate-500 uppercase tracking-widest mb-0.5">Current Action</div>
                  <div className="text-sm font-bold text-white truncate">{gameState.recentEvent}</div>
                </div>
                {gameState.isCommercialBreak && (
                  <div className="flex-shrink-0 px-2 py-1 bg-amber-500/10 text-amber-500 text-[9px] font-black border border-amber-500/20 rounded uppercase animate-pulse">
                    Break
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>

      <div className={`relative overflow-hidden rounded-3xl border transition-all duration-500 p-6 ${prediction ? getStatusStyles(prediction.recommendation) : 'bg-slate-900 border-slate-800'}`}>
        {loading && (
          <div className="absolute inset-0 bg-slate-950/40 backdrop-blur-[2px] z-10 flex flex-col items-center justify-center gap-2">
            <Loader2 className="w-8 h-8 text-blue-500 animate-spin" />
            <span className="text-[10px] font-black uppercase text-blue-400 tracking-[0.2em]">Analyzing...</span>
          </div>
        )}

        <div className="flex items-start gap-5">
          <div className={`p-4 rounded-2xl ${prediction?.recommendation === 'GO_NOW' ? 'bg-emerald-500/20 text-emerald-400' : prediction?.recommendation === 'WAIT' ? 'bg-rose-500/20 text-rose-400' : 'bg-blue-600/20 text-blue-400'}`}>
            {prediction?.recommendation === 'GO_NOW' ? <CheckCircle2 size={32} /> : prediction?.recommendation === 'WAIT' ? <AlertTriangle size={32} /> : <Zap size={32} className="animate-pulse" />}
          </div>

          <div className="flex-1">
            <div className="flex justify-between items-center mb-1">
              <h4 className="text-[11px] font-black uppercase tracking-[0.2em] opacity-60">Break Analysis</h4>
              {prediction && (
                <div className="flex items-center gap-1.5">
                  <Timer size={12} />
                  <span className="text-[11px] font-black uppercase">{prediction.estimatedWindow} Window</span>
                </div>
              )}
            </div>

            {!prediction ? (
              <div className="py-2">
                <p className="text-slate-500 text-sm font-medium leading-relaxed italic">
                  {predictionUnavailable
                    ? 'AI prediction unavailable (no Gemini API key configured or request failed).'
                    : gameState?.gamePhase === 'FINAL'
                      ? 'The game is over.'
                      : 'Waiting for the next game event...'}
                </p>
              </div>
            ) : (
              <div className="animate-in fade-in slide-in-from-top-2 duration-500">
                <h3 className="text-2xl font-black mb-2 uppercase tracking-tight">
                  {prediction.recommendation.replace('_', ' ')}
                </h3>
                <p className="text-sm font-medium leading-relaxed opacity-90">
                  {prediction.reasoning}
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="absolute -right-4 -bottom-4 opacity-5 pointer-events-none">
          <Volume2 size={120} />
        </div>
      </div>

      <div className="px-2">
        <button
          onClick={() => setIsAutoSyncing(!isAutoSyncing)}
          className={`text-[10px] font-bold uppercase tracking-widest transition-colors ${
            !isAutoSyncing
              ? 'text-slate-500'
              : pollFailed
                ? 'text-rose-400'
                : isSimulated
                  ? 'text-amber-400'
                  : 'text-emerald-500'
          }`}
        >
          {!isAutoSyncing
            ? '○ Paused'
            : pollFailed
              ? '▲ Update failed'
              : isSimulated
                ? '● Simulated'
                : '● Auto-updating'}
        </button>
      </div>
    </div>
  );
};

export default PitStopPredictor;
