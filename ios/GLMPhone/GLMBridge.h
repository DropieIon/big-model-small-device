#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Objective-C wrapper around the C++ streaming engine. All work runs on a
/// private serial queue; callbacks are delivered on the main queue.
@interface GLMBridge : NSObject

/// `progress` (0...1, main queue) reports how much of the RAM-resident part is loaded.
/// `mappedMemory` (MoE, experimental): also pin weights as read-only file mappings, which
/// iOS doesn't count against the app's memory limit (see the book, 10.9).
- (nullable instancetype)initWithPath:(NSString *)path
                         mappedMemory:(BOOL)mappedMemory
                             progress:(nullable void (^)(double fraction))progress
                                error:(NSError **)error;

/// Appends `text` (already in the model's chat format) to the conversation and
/// streams the continuation. Generation stops at EOS, at any token in
/// `stopTokens` (special-token strings like "</tool_call>"), after `maxTokens`,
/// or on -cancel. The stopping token itself is NOT fed to the model.
/// Stats keys: promptTokens, promptSeconds, tokens, seconds, gb (read while
/// writing), drafted, accepted, passes, joules (CPU energy while writing), bgSeconds
/// (writing time with the app in the background). `onStats` fires after every step.
/// `stopReason` is one of: "eos", "stop", "length", "cancelled", "context".
- (void)generate:(NSString *)text
       maxTokens:(int)maxTokens
     temperature:(float)temperature
      stopTokens:(NSArray<NSString *> *)stopTokens
         onToken:(void (^)(NSString *piece))onToken
        onStatus:(void (^)(NSString *status))onStatus
         onStats:(void (^)(NSDictionary<NSString *, NSNumber *> *stats))onStats
      completion:(void (^)(NSDictionary<NSString *, NSNumber *> *stats, NSString *stopReason, NSString *_Nullable error))completion;

/// The model's own prompt for a plain chat turn ("{msg}" filled in).
- (NSString *)chatPromptFor:(NSString *)message first:(BOOL)first;

- (void)cancel;
- (void)resetConversation;
/// Conversation-state snapshots (run on the engine queue, completion on main).
- (void)saveStateTo:(NSString *)path completion:(void (^)(BOOL ok))completion;
- (void)loadStateFrom:(NSString *)path completion:(void (^)(BOOL ok))completion;
/// Book 17.41: text already in the restored state (cached prompt, saved chat), so its tokens
/// join the guess list as if the engine had read it. Guesses only: the text never changes.
- (void)noteContext:(NSString *)text;

@property(nonatomic, readonly) NSString *modelInfo;
/// GB of weights kept in RAM.
@property(nonatomic, readonly) double pinnedGB;
/// Tokens the MTP head guesses per step (0 = off, 1..4). Applies from the next reply.
@property(nonatomic) int draftLength;
/// Run big matmuls (reading prompts) on the GPU. Paused automatically while the app
/// is in the background, where iOS does not allow GPU work.
@property(nonatomic) BOOL useGPU;
@property(nonatomic, readonly) BOOL gpuAvailable;
/// Battery saver (Low Power Mode or a hot phone): the MTP head drafts only when it is
/// confident, so fewer guesses are thrown away. Output is unchanged. Applies from the next reply.
@property(nonatomic) BOOL powerSaving;
/// Qwen MoE model (expert cache, the options below apply). Fixed after phone tests (book
/// 17.21): all cores, every guessed expert read ahead, 2 flash reads at once.
@property(nonatomic, readonly) BOOL isMoE;
/// Fast mode (MoE, lossy): while writing, skip experts that are not in memory and get
/// less than 8% of a token's weight instead of reading them from flash. About 17% fewer
/// bytes read; replies change slightly (book 17.16). Next reply.
@property(nonatomic) BOOL fastMode;
/// Test (book 17.32): prompt matmuls in half precision on the GPU's matrix units (Metal 4
/// tensor ops). Not exact: replies change at rounding level. Next reply.
@property(nonatomic) BOOL gpuMatrixUnits;
/// Test (book 17.38, MoE): each reply's verify passes cycle through 1..8 tokens (7 guesses,
/// no early stop), to measure this phone's cost of verifying each count. Same text, slower.
@property(nonatomic) BOOL measureGuessCost;
/// Test (book 17.38, MoE, lossy): while writing, each token keeps its strongest experts until
/// they hold 70% of its routing weight (top-p); the rest are left out. Mac: -26% energy per
/// token, -32% flash, drift like fast mode. Next reply.
@property(nonatomic) BOOL fewerExperts;
/// Test (book 17.40): while writing (not reading the prompt), the engine thread runs at utility
/// priority, so iOS uses lower clocks and the efficiency cores more; flash reads keep their
/// priority. Same text. Mac: background priority cost 78% less energy per token at 1/5 the speed.
@property(nonatomic) BOOL efficiencyCores;
/// The tensor kernels compiled here and passed their self-test.
@property(nonatomic, readonly) BOOL gpuMatrixAvailable;
/// Experimental (MoE): read a long prompt layer by layer over up to 4 chunks of 2,048
/// tokens, so experts not in memory are read once per 8,192 tokens instead of once per
/// 2,048 (Mac: 57% fewer bytes read). Same replies (book 17.20). Next reply.
@property(nonatomic) BOOL prefillLayers;
/// Experimental: Q4 math sums each 32-weight block as integers, then one float step (less
/// work; replies change slightly, by rounding: 96% same top token on the Mac, book 17.24).
@property(nonatomic) BOOL fasterMath;
/// Experimental: with the GPU on, a long prompt's full attention runs on the GPU (MPS matrix
/// products); replies change slightly, by rounding (97.7% same top token on the Mac, book
/// 17.28). Next reply.
@property(nonatomic) BOOL gpuAttention;

/// So little memory was free when the model opened that most of it streams from flash.
/// Cleared once more is pinned (before a reply, when iOS has freed memory).
@property(nonatomic, readonly) BOOL lowMemory;
/// GB pinned as file mappings (mappedMemory).
@property(nonatomic, readonly) double mappedGB;
/// True for Qwen3.5/3.8-architecture models (native <tool_call> format).
@property(nonatomic, readonly) BOOL supportsTools;
@property(nonatomic, readonly) int contextUsed;
@property(nonatomic, readonly) int contextMax;

/// Speed test of the MoE's hot kernels (4-bit expert and projection matmuls, plain memory
/// reads) on 1 thread, 2, the performance cores, and all cores; ~20 s, about 115 MB
/// extra memory. Calls `done` on the main queue with a text report. Book 17.10.
+ (void)runSpeedTestWithModel:(nullable NSString *)modelPath done:(void (^)(NSString *report))done;

@end

/// Runs JavaScript in an isolated JavaScriptCore context: no network, a
/// wall-clock limit, console.log captured, and `fs` confined to one folder.
@interface GLMJSSandbox : NSObject
+ (NSString *)run:(NSString *)code inDirectory:(NSString *)dir timeLimit:(double)seconds;
@end

NS_ASSUME_NONNULL_END
