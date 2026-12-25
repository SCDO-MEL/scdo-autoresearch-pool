// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @dev Minimal view of the deployed PoolContributionRegistry snapshots.
interface IPoolContributionRegistry {
    struct Snapshot {
        uint256 campaignId;
        bytes32 ledgerHash;
        uint256 totalCredits;
        uint256 workerCount;
        uint256 recordedAt;
    }

    function snapshotCount() external view returns (uint256);

    function getSnapshot(uint256 id) external view returns (Snapshot memory);
}

/// @title PoolRewardDistributor - pro-rata native SCDO pool payouts on SCDO Shard0
/// @notice Funds a campaign reward pool, finalizes worker credits against a
///         PoolContributionRegistry snapshot, and lets each credited payout
///         address pull its share. Holds native SCDO. Settlement is pull-based:
///         there is no push loop over workers.
/// @dev Deploy on SCDO Shard0 (EVM, chain id 5680) with solc 0.8.24 and
///      evm_version paris. `registry` is immutable so the snapshot source
///      cannot be swapped after construction.
contract PoolRewardDistributor {
    uint256 public constant SCDO_SHARD0_CHAIN_ID = 5680;

    address public immutable owner;
    address public immutable resolver;
    IPoolContributionRegistry public immutable registry;

    struct Pool {
        address funder;
        uint64 claimDeadline;
        uint256 totalReward;
        uint256 remaining;
        uint256 snapshotIndex;
        uint256 totalCredits;
        uint256 allocated;
        bool finalized;
        bool reclaimed;
    }

    mapping(uint256 => Pool) private _pools;
    mapping(uint256 => mapping(address => uint256)) public credits;
    mapping(uint256 => mapping(address => bool)) public claimed;
    mapping(uint256 => bool) public poolExists;

    uint256 private _locked = 1;

    event PoolCreated(uint256 indexed campaignId, address indexed funder, uint256 amount, uint64 claimDeadline);
    event PoolToppedUp(uint256 indexed campaignId, address indexed funder, uint256 amount, uint256 totalReward);
    event PoolFinalized(
        uint256 indexed campaignId,
        uint256 indexed snapshotIndex,
        uint256 totalCredits,
        uint256 workerCount,
        uint256 totalReward
    );
    event RewardClaimed(uint256 indexed campaignId, address indexed worker, uint256 amount);
    event UnclaimedReclaimed(uint256 indexed campaignId, address indexed to, uint256 amount);

    error WrongChain();
    error ZeroAddress();
    error NotResolver();
    error NotFunderOrOwner();
    error RewardRequired();
    error DeadlineNotFuture();
    error PoolAlreadyExists();
    error UnknownPool();
    error PoolFinalizedAlready();
    error PoolNotFinalized();
    error LengthMismatch();
    error EmptyWorkers();
    error BadSnapshot();
    error SnapshotCampaignMismatch();
    error ZeroTotalCredits();
    error ZeroWorker();
    error ZeroCredits();
    error DuplicateWorker();
    error CreditSumMismatch();
    error WorkerCountMismatch();
    error NothingToClaim();
    error AlreadyClaimed();
    error DeadlineNotPassed();
    error AlreadyReclaimed();
    error TransferFailed();
    error ReentrantCall();

    modifier onlyResolver() {
        if (msg.sender != resolver && msg.sender != owner) revert NotResolver();
        _;
    }

    modifier nonReentrant() {
        if (_locked != 1) revert ReentrantCall();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(address resolver_, address registry_) {
        if (block.chainid != SCDO_SHARD0_CHAIN_ID) revert WrongChain();
        if (registry_ == address(0)) revert ZeroAddress();
        owner = msg.sender;
        resolver = resolver_ == address(0) ? msg.sender : resolver_;
        registry = IPoolContributionRegistry(registry_);
    }

    /// @notice Fund a native SCDO reward pool for `campaignId`.
    function createPool(uint256 campaignId, uint64 claimDeadline) external payable {
        if (msg.value == 0) revert RewardRequired();
        if (claimDeadline <= block.timestamp) revert DeadlineNotFuture();
        if (poolExists[campaignId]) revert PoolAlreadyExists();

        poolExists[campaignId] = true;
        Pool storage p = _pools[campaignId];
        p.funder = msg.sender;
        p.claimDeadline = claimDeadline;
        p.totalReward = msg.value;
        p.remaining = msg.value;

        emit PoolCreated(campaignId, msg.sender, msg.value, claimDeadline);
    }

    /// @notice Add native SCDO to an unfinalized pool.
    function topUpPool(uint256 campaignId) external payable {
        if (msg.value == 0) revert RewardRequired();
        if (!poolExists[campaignId]) revert UnknownPool();
        Pool storage p = _pools[campaignId];
        if (p.finalized) revert PoolFinalizedAlready();
        if (p.reclaimed) revert AlreadyReclaimed();

        p.totalReward += msg.value;
        p.remaining += msg.value;

        emit PoolToppedUp(campaignId, msg.sender, msg.value, p.totalReward);
    }

    /// @notice Bind worker credits to a registry snapshot. Callable once.
    /// @dev `sum(credits)` must equal `snapshot.totalCredits`. Zero addresses,
    ///      zero credit rows, and duplicate workers are rejected.
    function finalizePool(
        uint256 campaignId,
        uint256 snapshotIndex,
        address[] calldata workers,
        uint256[] calldata creditUnits
    ) external onlyResolver {
        if (!poolExists[campaignId]) revert UnknownPool();
        Pool storage p = _pools[campaignId];
        if (p.finalized) revert PoolFinalizedAlready();
        if (p.reclaimed) revert AlreadyReclaimed();
        if (workers.length != creditUnits.length) revert LengthMismatch();
        if (workers.length == 0) revert EmptyWorkers();
        if (snapshotIndex >= registry.snapshotCount()) revert BadSnapshot();

        IPoolContributionRegistry.Snapshot memory snap = registry.getSnapshot(snapshotIndex);
        if (snap.campaignId != campaignId) revert SnapshotCampaignMismatch();
        if (snap.totalCredits == 0) revert ZeroTotalCredits();
        if (snap.workerCount != workers.length) revert WorkerCountMismatch();

        uint256 sum = _storeCredits(campaignId, workers, creditUnits);
        if (sum != snap.totalCredits) revert CreditSumMismatch();

        p.snapshotIndex = snapshotIndex;
        p.totalCredits = snap.totalCredits;
        p.finalized = true;

        emit PoolFinalized(campaignId, snapshotIndex, snap.totalCredits, workers.length, p.totalReward);
    }

    function _storeCredits(
        uint256 campaignId,
        address[] calldata workers,
        uint256[] calldata creditUnits
    ) private returns (uint256 sum) {
        for (uint256 i = 0; i < workers.length; i++) {
            address worker = workers[i];
            uint256 units = creditUnits[i];
            if (worker == address(0)) revert ZeroWorker();
            if (units == 0) revert ZeroCredits();
            if (credits[campaignId][worker] != 0) revert DuplicateWorker();
            credits[campaignId][worker] = units;
            sum += units;
        }
    }

    /// @notice Pull the caller's pro-rata share: `(totalReward * workerCredits) / totalCredits`.
    function claim(uint256 campaignId) external nonReentrant {
        if (!poolExists[campaignId]) revert UnknownPool();
        Pool storage p = _pools[campaignId];
        if (!p.finalized) revert PoolNotFinalized();
        if (p.reclaimed) revert AlreadyReclaimed();

        uint256 workerCredits = credits[campaignId][msg.sender];
        if (workerCredits == 0) revert NothingToClaim();
        if (claimed[campaignId][msg.sender]) revert AlreadyClaimed();

        uint256 entitlement = (p.totalReward * workerCredits) / p.totalCredits;
        claimed[campaignId][msg.sender] = true;
        p.allocated += entitlement;
        p.remaining -= entitlement;

        if (entitlement > 0) {
            (bool ok, ) = payable(msg.sender).call{value: entitlement}("");
            if (!ok) revert TransferFailed();
        }

        emit RewardClaimed(campaignId, msg.sender, entitlement);
    }

    /// @notice After `claimDeadline`, the funder or owner sweeps unclaimed SCDO and rounding dust.
    function reclaimUnclaimed(uint256 campaignId, address payable to) external nonReentrant {
        if (!poolExists[campaignId]) revert UnknownPool();
        if (to == address(0)) revert ZeroAddress();
        Pool storage p = _pools[campaignId];
        if (msg.sender != p.funder && msg.sender != owner) revert NotFunderOrOwner();
        if (p.reclaimed) revert AlreadyReclaimed();
        if (block.timestamp <= p.claimDeadline) revert DeadlineNotPassed();

        uint256 amount = p.remaining;
        p.remaining = 0;
        p.reclaimed = true;

        if (amount > 0) {
            (bool ok, ) = to.call{value: amount}("");
            if (!ok) revert TransferFailed();
        }

        emit UnclaimedReclaimed(campaignId, to, amount);
    }

    function getPool(uint256 campaignId) external view returns (Pool memory) {
        if (!poolExists[campaignId]) revert UnknownPool();
        return _pools[campaignId];
    }

    function entitlementOf(uint256 campaignId, address worker) external view returns (uint256) {
        if (!poolExists[campaignId]) revert UnknownPool();
        Pool storage p = _pools[campaignId];
        if (!p.finalized || p.totalCredits == 0) {
            return 0;
        }
        return (p.totalReward * credits[campaignId][worker]) / p.totalCredits;
    }
}
